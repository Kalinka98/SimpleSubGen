"""Explicit, sequential offline ASR batches; references stay evaluator-only.

A plan freezes inputs, conditions and model assets. The small resume ledger binds
exact completed runs; it never chooses the newest directory or changes a run.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path
from uuid import uuid4

from .artifacts import artifact_path, read_json, sha256_file, utc_now, write_json

CONDITIONS = {
    "whisper-v1": ("whisper", "fixed", 0.0, "timestamp-iou"),
    "parakeet-control": ("parakeet", "fixed", 0.0, "timestamp-iou"),
    "qwen-asr-control": ("qwen-asr", "fixed", 0.0, "timestamp-iou"),
    "parakeet-fixed-midpoint": ("parakeet", "fixed", 5.0, "midpoint-ownership"),
    "parakeet-silence-midpoint": ("parakeet", "silence", 5.0, "midpoint-ownership"),
}
DEFAULTS = {
    "device": "cuda",
    "language": "en",
    "source_offset": 0.0,
    "chunk_seconds": 30.0,
    "chunk_strategy": "fixed",
    "overlap_seconds": 0.0,
    "reconciliation_strategy": "timestamp-iou",
    "audio_mode": "original",
    "audio_channel": None,
    "enhancement": "none",
    "max_new_tokens": 512,
    "min_free_vram_mib": 2048,
}


def _digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def _new_json(path: Path, value: dict) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Choose a new immutable artifact path: {path}")
    write_json(path, value)


def _absolute(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve(strict=True)


def _model_assets(path: Path, backend: str) -> dict:
    """Hash the actual mounted files, including caches without preparation records."""
    record = path / "benchmark-model.json" if path.is_dir() else path.with_suffix(".identity.json")
    prepared = read_json(record) if record.is_file() else {}
    files = (
        sorted(
            p
            for p in path.rglob("*")
            if p.is_file()
            and ".cache" not in p.relative_to(path).parts
            and p.name != "benchmark-model.json"
        )
        if path.is_dir()
        else [path]
    )
    identities = {
        str(p.relative_to(path)) if path.is_dir() else p.name: {
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }
        for p in files
    }
    if not identities or (prepared and prepared.get("files") != identities):
        raise ValueError("Model files differ from the prepared asset record or are empty")
    repository, revision = prepared.get("repository"), prepared.get("revision")
    if (
        not prepared
        and path.parent.name == "snapshots"
        and re.fullmatch(r"[0-9a-f]{40}", path.name)
        and path.parent.parent.name.startswith("models--")
    ):
        repository = path.parent.parent.name.removeprefix("models--").replace("--", "/")
        revision = path.name
    return {
        "backend": backend,
        "repository": repository,
        "revision": revision,
        "files": identities,
        "asset_manifest_sha256": sha256_file(record) if record.is_file() else None,
    }


def _effective(manifest: dict) -> dict:
    configuration = {**(manifest.get("experiment") or {}), **(manifest.get("configuration") or {})}
    return {
        "backend": configuration.get("backend"),
        **{key: configuration.get(key, default) for key, default in DEFAULTS.items()},
    }


def _runtime_assets(files: dict) -> dict:
    """Documentation presence does not change the loaded checkpoint or tokenizer."""
    return {
        key: value
        for key, value in files.items()
        if Path(key).suffix.lower() != ".md"
        and Path(key).name != ".gitattributes"
        and not Path(key).name.upper().startswith(("README", "LICENSE", "NOTICE"))
    }


def _reserved_title(title: str) -> bool:
    key = re.sub(r"[^a-z0-9]", "", title.casefold())
    return "blackmirror" in key or "rickandmorty" in key


def _compatible(job: dict, manifest: dict, *, allow_replay: bool = False) -> bool:
    if (
        manifest.get("kind") != "run"
        or manifest.get("mode") != "experiment-asr"
        or manifest.get("status") != "complete"
        or manifest.get("input", {}).get("sha256") != job["inference"]["audio_sha256"]
    ):
        return False
    actual, expected = _effective(manifest), job["configuration"]
    if allow_replay:
        actual["reconciliation_strategy"] = expected["reconciliation_strategy"]
    if any(actual.get(key) != value for key, value in expected.items()):
        return False
    backend = expected["backend"]
    model, target = (manifest.get("models") or {}).get(backend) or {}, job["model"]["identity"]
    if _runtime_assets(model.get("files") or {}) != _runtime_assets(target["files"]):
        return False
    if any(
        model.get(key) and target.get(key) and model[key] != target[key]
        for key in ("repository", "revision")
    ):
        return False
    # Exact original stream/media/offset must accompany the decoded audio hash.
    origin = (manifest.get("origin") or {}).get("media_identity") or {}
    for key, value in job["inference"]["media_identity"].items():
        if origin.get(key) != value:
            return False
    return True


def _binding(directory: Path, *, operation: str, image_id: str | None = None) -> dict:
    manifest = read_json(directory / "manifest.json")
    transcript = artifact_path(directory, manifest["artifacts"]["transcript"])
    return {
        "status": "complete",
        "operation": operation,
        "run_dir": str(directory.resolve()),
        "run_id": manifest.get("run_id", directory.name),
        "manifest_sha256": sha256_file(directory / "manifest.json"),
        "transcript_sha256": sha256_file(transcript),
        "actual_image_id": image_id,
        "actual_image_id_reason": None
        if image_id
        else "Historical manifest does not record its container image ID; not inferred from a tag",
    }


def validate_binding(job: dict, binding: dict) -> dict:
    """Return the matching immutable run or raise; shared by evaluator reports."""
    directory = Path(binding["run_dir"]).resolve(strict=True)
    if sha256_file(directory / "manifest.json") != binding["manifest_sha256"]:
        raise ValueError("Bound run manifest changed")
    manifest = read_json(directory / "manifest.json")
    if manifest.get("run_id", directory.name) != binding["run_id"]:
        raise ValueError("Bound run ID differs")
    if not _compatible(job, manifest):
        raise ValueError("Bound run input/model/configuration/stream identity differs")
    transcript = artifact_path(directory, manifest["artifacts"]["transcript"])
    if sha256_file(transcript) != binding["transcript_sha256"]:
        raise ValueError("Bound transcript changed")
    document = read_json(transcript)
    if (
        document.get("kind") != "transcript"
        or document.get("input_provenance") not in {"asr_experimental", "asr_v1"}
        or document.get("input_identity", {}).get("sha256") != job["inference"]["audio_sha256"]
    ):
        raise ValueError("Bound candidate is not a generated transcript for this audio")
    return manifest


def plan_batch(selection_path: Path, config_path: Path, output_path: Path) -> dict:
    """Freeze only development jobs, with evaluator references in a separate section."""
    selection_path, config_path = Path(selection_path).resolve(), Path(config_path).resolve()
    selection, config = read_json(selection_path), read_json(config_path)
    if selection.get("kind") != "asr_selection" or config.get("kind") != "asr_batch_configuration":
        raise ValueError("Expected ASR selection and batch configuration artifacts")
    root = config_path.parent
    guards = {
        "min_available_ram_mib": 8192,
        "min_free_vram_mib": 2048,
        "min_free_disk_gib": 10.0,
        "memory_gib": 16,
        "cpus": 4,
        **config.get("guards", {}),
    }
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in guards.values()
    ):
        raise ValueError("Batch guards must be finite numbers, never boolean flags")
    if (
        guards["min_available_ram_mib"] < 8192
        or guards["min_free_vram_mib"] < 2048
        or guards["min_free_disk_gib"] < 10
        or not 0 < guards["memory_gib"] <= 16
        or not 0 < guards["cpus"] <= 4
    ):
        raise ValueError("Batch resource guards must retain established reserves and limits")
    for key in ("min_available_ram_mib", "min_free_vram_mib"):
        if guards[key] != int(guards[key]):
            raise ValueError("Memory reserve measurements use whole MiB")
        guards[key] = int(guards[key])
    models = {}
    for backend in ("whisper", "parakeet", "qwen-asr"):
        model = dict(config["models"][backend])
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", model.get("image_id", "")):
            raise ValueError("Record the inspected immutable Docker image ID for each model")
        model_path = _absolute(model["model_path"], root)
        models[backend] = {
            **model,
            "model_path": str(model_path),
            "identity": _model_assets(model_path, backend),
        }
        if model.get("identity_manifest_path"):
            evidence = _absolute(model["identity_manifest_path"], root)
            identity = (read_json(evidence).get("models") or {}).get(backend) or {}
            if _runtime_assets(identity.get("files") or {}) != _runtime_assets(
                models[backend]["identity"]["files"]
            ):
                raise ValueError(
                    "Explicit historical model record differs from actual runtime assets"
                )
            models[backend]["identity_manifest_path"] = str(evidence)
            models[backend]["identity_manifest_sha256"] = sha256_file(evidence)
    run_roots = [_absolute(value, root) for value in config.get("run_roots", [])]
    # Only explicitly configured local roots; deterministic paths, never filesystem times.
    existing = []
    for run_root in run_roots:
        for path in sorted(run_root.glob("runs/*/manifest.json")):
            try:
                existing.append((path.parent, read_json(path)))
            except (OSError, ValueError):
                continue
    jobs, references, holdout, seen = [], {}, [], set()
    development_titles, holdout_titles = set(), set()
    for sample in selection.get("samples", []):
        sample_id = sample["sample_id"]
        if sample_id in seen:
            raise ValueError("Selection sample IDs must be unique")
        seen.add(sample_id)
        title_key = sample.get("title_id") or sample["title"].casefold()
        if sample["split"] == "holdout":
            holdout.append({key: sample[key] for key in ("sample_id", "title", "split")})
            holdout_titles.add(title_key)
            continue
        if sample["split"] != "development":
            raise ValueError("Unknown dataset split")
        if _reserved_title(sample["title"]):
            raise ValueError("Black Mirror and Rick and Morty remain independent holdout titles")
        development_titles.add(title_key)
        directory = _absolute(sample["sample_directory"], selection_path.parent)
        sample_manifest = read_json(directory / "manifest.json")
        if (
            sample_manifest.get("kind") != "dataset_sample"
            or sample_manifest.get("status") != "complete"
            or sample_manifest.get("sample_id") != sample_id
            or sample_manifest.get("split", "development") != "development"
        ):
            raise ValueError(
                "Development selection must identify a complete prepared development sample"
            )
        artifacts = sample_manifest["artifacts"]
        audio = artifact_path(directory, artifacts["audio"]["path"])
        origin = artifact_path(directory, artifacts["audio_origin"]["path"])
        for path, key in ((audio, "audio"), (origin, "audio_origin")):
            if sha256_file(path) != artifacts[key]["sha256"]:
                raise ValueError("Prepared sample audio/origin changed")
        if audio.parent != origin.parent or audio.parent != directory / "inference" / "asr":
            raise ValueError(
                "Audio and origin must occupy the dedicated reference-free ASR directory"
            )
        if {p.name for p in audio.parent.iterdir()} != {audio.name, origin.name}:
            raise ValueError(
                "ASR input directory contains unexpected files; preserve reference isolation"
            )
        source = read_json(origin)
        if (
            source.get("kind") != "run"
            or source.get("audio", {}).get("sha256") != artifacts["audio"]["sha256"]
            or source.get("audio", {}).get("source_offset_seconds")
            != sample_manifest["selection"]["start_seconds"]
        ):
            raise ValueError("Prepared origin must bind this exact audio and timeline offset")
        media = {key: source["input"][key] for key in ("sha256", "selected_stream_index")}
        reference_path = _absolute(sample["reference_path"], selection_path.parent)
        reference = read_json(reference_path)
        ref_hash = sha256_file(reference_path)
        if sample.get("reference_sha256") and sample["reference_sha256"] != ref_hash:
            raise ValueError("Selected reference revision changed")
        if reference.get("kind") != "reference" or reference.get("language") != "en":
            raise ValueError("ASR evaluator needs an explicit English reference revision")
        if reference.get("input_identity", {}).get("audio_sha256") != artifacts["audio"]["sha256"]:
            raise ValueError("Reference revision must identify this exact sample audio")
        quality = reference.get("quality_tier", "unverified_embedded")
        if quality not in {"unverified_embedded", "human_reviewed_subtitle", "verified_verbatim"}:
            raise ValueError("Unknown reference quality tier")
        if sample.get("reference_quality_tier", quality) != quality:
            raise ValueError("Selected reference tier differs from its frozen document")
        references[sample_id] = {
            "reference_path": str(reference_path),
            "reference_sha256": ref_hash,
            "reference_quality_tier": quality,
            "reference_revision": reference.get("revision", reference_path.name),
            "sample_manifest_path": str(directory / "manifest.json"),
            "sample_manifest_sha256": sha256_file(directory / "manifest.json"),
        }
        inference = {
            "audio_path": str(audio),
            "audio_sha256": artifacts["audio"]["sha256"],
            "origin_path": str(origin),
            "origin_sha256": artifacts["audio_origin"]["sha256"],
            "source_offset_seconds": sample_manifest["selection"]["start_seconds"],
            "media_identity": media,
        }
        for condition, (backend, strategy, overlap, reconciliation) in CONDITIONS.items():
            configuration = {
                "backend": backend,
                **DEFAULTS,
                "source_offset": inference["source_offset_seconds"],
                "chunk_strategy": strategy,
                "overlap_seconds": overlap,
                "reconciliation_strategy": reconciliation,
                "min_free_vram_mib": guards["min_free_vram_mib"],
            }
            job = {
                "sample_id": sample_id,
                "title": sample["title"],
                "split": "development",
                "condition": condition,
                "inference": copy.deepcopy(inference),
                "configuration": configuration,
                "model": copy.deepcopy(models[backend]),
            }
            job["job_id"] = _digest(job)[:24]
            job["reuse"] = None
            for candidate, manifest in existing:
                if _compatible(job, manifest):
                    try:
                        binding = _binding(candidate, operation="reused")
                        validate_binding(job, binding)
                        job["reuse"] = binding
                        break
                    except (KeyError, OSError, ValueError):
                        continue
            if job["reuse"] is None and reconciliation == "midpoint-ownership":
                for candidate, manifest in existing:
                    if _compatible(job, manifest, allow_replay=True):
                        try:
                            binding = _binding(candidate, operation="replay_required")
                        except (KeyError, OSError, ValueError):
                            continue
                        job["reuse"] = binding
                        break
            jobs.append(job)
    if development_titles & holdout_titles:
        raise ValueError("Whole holdout titles must remain independent from development")
    if not jobs:
        raise ValueError("No prepared development samples selected")
    output_root = Path(config["output_root"]).expanduser()
    if not output_root.is_absolute():
        output_root = root / output_root
    code_root = _absolute(
        config.get("code_root", str(Path(__file__).resolve().parent.parent)), root
    )
    torch_cache = _absolute(config["torch_cache"], root)
    output_root = output_root.resolve()
    if not output_root.is_relative_to(code_root / "data" / "benchmarks"):
        raise ValueError(
            "Batch output must remain in application-controlled data/benchmarks storage"
        )
    forbidden = [torch_cache, *(Path(model["model_path"]) for model in models.values())]
    for sample in selection["samples"]:
        if sample.get("sample_directory"):
            forbidden.append(_absolute(sample["sample_directory"], selection_path.parent))
        if sample.get("media_path"):
            media_path = Path(sample["media_path"]).expanduser()
            if not media_path.is_absolute():
                media_path = selection_path.parent / media_path
            forbidden.append(media_path.resolve().parent)
    if any(output_root.is_relative_to(path) for path in forbidden):
        raise ValueError(
            "Batch outputs must be separate from source media, samples and model/cache inputs"
        )
    source_files = sorted((code_root / "benchmarks").glob("*.py"))
    for package in ("config", "transcription", "core"):
        source_files.extend(sorted((code_root / package).rglob("*.py")))
    plan = {
        "schema_version": 1,
        "kind": "asr_batch_plan",
        "created_at": utc_now(),
        "selection": {"path": str(selection_path), "sha256": sha256_file(selection_path)},
        "configuration": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "guards": guards,
        "code_root": str(code_root),
        "torch_cache": str(torch_cache),
        "code_sha256": {
            str(path.relative_to(code_root)): sha256_file(path) for path in source_files
        },
        "code_sha256_note": (
            "Orchestrator host source snapshot. Only the benchmark package is mounted into inference; "
            "V1 application modules are loaded from the pinned image. These host hashes do not attest "
            "the baked implementation; see each Whisper worker's runtime.v1_runtime evidence."
        ),
        "output_root": str(output_root.resolve()),
        "jobs": jobs,
        "evaluation": {"samples": references},
        "reserved_holdout": holdout,
        "historical_compatibility_note": "Reuse checks exact audio/media/stream, runtime model file hashes "
        "(documentation excluded) and "
        "effective settings. Historical runtime packages remain recorded; unavailable image IDs "
        "are not reconstructed from current tags. No reference content influences reuse.",
    }
    plan["plan_id"] = _digest(plan)
    _new_json(Path(output_path), plan)
    return plan


def validate_plan(path: Path) -> dict:
    plan = read_json(path)
    identity = plan.get("plan_id")
    if plan.get("kind") != "asr_batch_plan" or identity != _digest(
        {key: value for key, value in plan.items() if key != "plan_id"}
    ):
        raise ValueError("Batch plan identity changed")
    if any(
        job.get("split") != "development" or _reserved_title(job.get("title", ""))
        for job in plan["jobs"]
    ):
        raise ValueError("This batch runner refuses holdout inference")
    return plan


def docker_command(plan: dict, job: dict, output: Path, container_name: str) -> list[str]:
    """Only individual input files are mounted; no dataset or reference parent mount."""
    model, source, settings = job["model"], job["inference"], job["configuration"]
    guards = plan["guards"]
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--gpus",
        "all",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,exec,size=1g",
        f"--memory={guards['memory_gib']}g",
        f"--memory-swap={guards['memory_gib']}g",
        f"--cpus={guards['cpus']}",
        "--security-opt",
        "label=disable",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
    ]
    for key, value in {
        "HOME": "/tmp",
        "HF_HOME": "/tmp/huggingface",
        "HF_HUB_CACHE": "/tmp/huggingface/hub",
        "HF_XET_CACHE": "/tmp/huggingface/xet",
        "HF_HUB_OFFLINE": "1",
        "SIMPLESUBGEN_BENCHMARK_PRIVATE_PID": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TORCH_HOME": "/torch-cache",
        "TARGET_LANGUAGES": "en,bg",
        "PREFERRED_AUDIO_LANGUAGE": "en,fr,it,es,ja,de",
    }.items():
        command.extend(["-e", f"{key}={value}"])
    mounts = [
        (str(Path(plan["code_root"]) / "benchmarks"), "/app/benchmarks", True),
        (source["audio_path"], "/input/audio.wav", True),
        (source["origin_path"], "/input/audio-origin.json", True),
        (plan["torch_cache"], "/torch-cache", True),
        (str(output.resolve()), "/output", False),
    ]
    model_path = Path(model["model_path"])
    symlinks = model_path.is_dir() and any(
        (model_path / relative).is_symlink() for relative in model["identity"]["files"]
    )
    if symlinks:
        # HF snapshot links point outside the snapshot. Bind their resolved assets
        # individually, so /model remains self-contained without copying weights.
        mounts.extend(
            (str((model_path / relative).resolve(strict=True)), "/model/" + relative, True)
            for relative in model["identity"]["files"]
        )
        if (model_path / "benchmark-model.json").is_file():
            mounts.append(
                (str(model_path / "benchmark-model.json"), "/model/benchmark-model.json", True)
            )
    else:
        mounts.append((str(model_path), "/model", True))
    for host, target, readonly in mounts:
        if "," in host:
            raise ValueError("Docker bind paths must not contain commas")
        command.extend(
            ["--mount", f"type=bind,src={host},dst={target}" + (",readonly" if readonly else "")]
        )
    if settings["backend"] == "whisper":
        command.extend(
            ["--entrypoint", "/app/.venv/bin/python", model["image_id"], "-m", "benchmarks"]
        )
    else:
        command.append(model["image_id"])
    command.extend(
        [
            "experiment-asr",
            "--model-path",
            "/model",
            "--audio",
            "/input/audio.wav",
            "--origin-manifest",
            "/input/audio-origin.json",
            "--output-root",
            "/output",
            "--min-available-ram-mib",
            str(guards["min_available_ram_mib"]),
            "--min-free-disk-gib",
            str(guards["min_free_disk_gib"]),
        ]
    )
    for key, value in settings.items():
        if value is not None:
            command.extend(["--" + key.replace("_", "-"), str(value)])
    return command


def _printed_run(output: str, output_root: Path) -> Path:
    matches = re.findall(r"^Run:\s*/output/runs/([A-Za-z0-9_-]+)\s*$", output, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError("Inference did not print exactly one explicit run ID; inspect saved logs")
    return output_root / "runs" / matches[0]


def _docker_execute(plan: dict, job: dict, attempt: dict) -> Path:
    directory = Path(attempt["directory"])
    command = docker_command(plan, job, directory / "output", attempt["container_name"])
    write_json(directory / "command.json", {"schema_version": 1, "command": command})
    # Log streams are durable even if the supervising process is interrupted.
    with (
        (directory / "stdout.log").open("w") as stdout,
        (directory / "stderr.log").open("w") as stderr,
    ):
        subprocess.run(command, stdout=stdout, stderr=stderr, check=False)
    return _printed_run((directory / "stdout.log").read_text(), directory / "output")


def execute_batch(
    plan_path: Path,
    state_path: Path,
    *,
    execute: bool = False,
    max_new_jobs: int | None = None,
    executor=None,
) -> dict:
    """Bind successes; --execute permits at most max_new_jobs new attempts, if set.

    Reused, already completed and recovered runs do not consume the per-invocation
    budget. New inference and CPU replay attempts each consume one slot, including
    failures. All compatible historical successes are bound even after the limit.

    A running attempt after an interrupted supervisor is recovered only from its
    printed run ID. Otherwise it blocks resume until the named container is checked;
    blindly repeating it could overlap models or duplicate a completed inference.
    """
    if max_new_jobs is not None and (
        isinstance(max_new_jobs, bool) or not isinstance(max_new_jobs, int) or max_new_jobs < 1
    ):
        raise ValueError("max_new_jobs must be a positive integer")
    plan_path, state_path = Path(plan_path).resolve(), Path(state_path).resolve()
    plan = validate_plan(plan_path)
    output_root = Path(plan["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    lock_path = Path(plan["code_root"]) / "data" / "benchmarks" / ".asr-batch.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another ASR batch owns the sequential execution lock") from exc
        if state_path.exists():
            state = read_json(state_path)
            if (
                state.get("kind") != "asr_batch_state"
                or state.get("plan_id") != plan["plan_id"]
                or state.get("plan_sha256") != sha256_file(plan_path)
            ):
                raise ValueError("Resume ledger belongs to a different or changed plan")
        else:
            state = {
                "schema_version": 1,
                "kind": "asr_batch_state",
                "plan_id": plan["plan_id"],
                "plan_sha256": sha256_file(plan_path),
                "created_at": utc_now(),
                "jobs": {},
            }
        checked_models = set()
        new_jobs = 0
        execution_stopped = False
        for job in plan["jobs"]:
            key = job["job_id"]
            row = state["jobs"].setdefault(key, {"status": "pending", "attempts": []})
            if row["status"] == "complete":
                validate_binding(job, row)
                continue
            if row["status"] == "running":
                attempt = row["attempts"][-1]
                try:
                    printed = (Path(attempt["directory"]) / "stdout.log").read_text()
                    directory = _printed_run(printed, Path(attempt["directory"]) / "output")
                    binding = _binding(
                        directory, operation="recovered", image_id=job["model"]["image_id"]
                    )
                    validate_binding(job, binding)
                    row.update(binding)
                    write_json(state_path, state)
                    continue
                except (KeyError, OSError, ValueError) as exc:
                    raise ValueError(
                        "Unresolved running attempt; inspect its named container and logs "
                        f"before retrying: {attempt['container_name']}"
                    ) from exc
            reuse = job.get("reuse")
            if reuse and reuse["operation"] != "replay_required":
                validate_binding(job, reuse)
                row.update(reuse)
                write_json(state_path, state)
                continue
            if (
                not execute
                or execution_stopped
                or (max_new_jobs is not None and new_jobs >= max_new_jobs)
            ):
                continue
            for relative, digest in plan.get("code_sha256", {}).items():
                if sha256_file(Path(plan["code_root"]) / relative) != digest:
                    raise ValueError(
                        "Frozen benchmark code changed; prepare a new plan before inference"
                    )
            backend = job["configuration"]["backend"]
            if not reuse and backend not in checked_models:
                if (
                    _model_assets(Path(job["model"]["model_path"]), backend)
                    != job["model"]["identity"]
                ):
                    raise ValueError("Frozen local model assets changed")
                checked_models.add(backend)
            for field in ("audio", "origin"):
                if (
                    sha256_file(job["inference"][field + "_path"])
                    != job["inference"][field + "_sha256"]
                ):
                    raise ValueError("Frozen inference input changed")
            attempt_id = uuid4().hex[:12]
            directory = output_root / key / attempt_id
            (directory / "output").mkdir(parents=True, exist_ok=False)
            attempt = {
                "attempt_id": attempt_id,
                "directory": str(directory),
                "started_at": utc_now(),
                "container_name": f"simplesubgen-asr-{key[:12]}-{attempt_id}",
            }
            row["attempts"].append(attempt)
            row.update(status="running", error=None)
            write_json(state_path, state)
            new_jobs += 1
            try:
                if reuse:
                    # Exact frozen source only; replay never reads sample references or media.
                    source = Path(reuse["run_dir"])
                    if (
                        sha256_file(source / "manifest.json") != reuse["manifest_sha256"]
                        or sha256_file(
                            artifact_path(
                                source,
                                read_json(source / "manifest.json")["artifacts"]["transcript"],
                            )
                        )
                        != reuse["transcript_sha256"]
                    ):
                        raise ValueError("Frozen replay source changed")
                    from .replay import replay_reconciliation

                    result = replay_reconciliation(
                        source, strategy="midpoint-ownership", output_root=directory / "output"
                    )
                    operation, image_id = "replayed", None
                else:
                    result = (executor or _docker_execute)(plan, job, attempt)
                    operation, image_id = "inferred", job["model"]["image_id"]
                attempt["run_dir"] = str(Path(result).resolve())
                binding = _binding(Path(result), operation=operation, image_id=image_id)
                validate_binding(job, binding)
                row.update(binding)
                attempt["status"] = "complete"
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                attempt["status"] = "failed"
            finally:
                attempt["finished_at"] = utc_now()
                state["updated_at"] = utc_now()
                write_json(state_path, state)
            if row["status"] == "failed":
                # Preserve the failure; resume retries it before further new work.
                # Continue binding later historical successes without running models.
                execution_stopped = True
        write_json(state_path, state)
        return state


def _positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def add_commands(commands) -> None:
    plan = commands.add_parser(
        "asr-batch-plan", help="Freeze development ASR matrix without inference"
    )
    plan.add_argument("--selection", required=True, type=Path)
    plan.add_argument("--config", required=True, type=Path)
    plan.add_argument("--output", required=True, type=Path)
    run = commands.add_parser(
        "asr-batch-run", help="Preview reusable runs; explicitly execute/resume sequential ASR"
    )
    run.add_argument("--plan", required=True, type=Path)
    run.add_argument("--state", required=True, type=Path)
    run.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly permit missing GPU inference and CPU replays",
    )
    run.add_argument(
        "--max-new-jobs",
        type=_positive_integer,
        help="Limit newly started inference/replay attempts per invocation; reused runs are free",
    )


def dispatch(args) -> int:
    if args.command == "asr-batch-plan":
        plan = plan_batch(args.selection, args.config, args.output)
        print(
            f"Plan: {args.output.resolve()}\nJobs: {len(plan['jobs'])}\n"
            f"Compatible existing runs: {sum(bool(j['reuse']) for j in plan['jobs'])}"
        )
        return 0
    state = execute_batch(
        args.plan, args.state, execute=args.execute, max_new_jobs=args.max_new_jobs
    )
    counts = {
        status: sum(row["status"] == status for row in state["jobs"].values())
        for status in ("complete", "pending", "failed", "running")
    }
    print(
        json.dumps(
            {
                "state": str(args.state.resolve()),
                "execute": args.execute,
                "max_new_jobs": args.max_new_jobs,
                **counts,
            }
        )
    )
    return int(bool(counts["failed"]))
