"""Small offline GPU stages for the single authorized Italian development clip.

No scanner, scheduler, reference reader, model acquisition or publication path.
The host prepares exact file contracts; workers receive media-derived inputs only.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
import resource
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

VERSION = "integrated-italian-runtime-v1"
CONTRACT_VERSION = "multilingual-v2"
AUDIO_SHA256 = "2e2080a0a84da20ab4aeb170cd82335ee4adb4ff585729f1762ba6e78f4e794a"
MEDIA_SHA256 = "705a585bfef2c021233692ea58b3a2adb5fad3221d6a15cd76f32cfd16bd9724"
ASR_PLAN = Path("data/benchmarks/datasets/expanded-asr-20261128/batch-plan.v2.json")
TRANSLATION_PLAN = Path("data/benchmarks/phase33-20261129/translation-refinement-20261129T193252-a0c424f4e701/report.json")
WHISPER_IMAGE = "sha256:842c2a4ea134224e4daeb7478632a2ce1295d576c8b1d8eca97f56b8404f13ed"
EUROLLM_IMAGE = "sha256:e2b3107a9e8d81540ec2dcf63d12982cd1d249dfcfa243e26fd92902409096af"
MODES = ("forced_alignment", "translation", "whisper_native")


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _read(path: Path) -> dict:
    def reject(value):
        raise ValueError(f"Nonfinite JSON value: {value}")
    result = json.loads(path.read_text(), parse_constant=reject)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def validate_lineage(lineage: dict) -> None:
    if (lineage.get("audio_sha256") != AUDIO_SHA256
            or lineage.get("audio_stream_index") != 1
            or lineage.get("source_offset_seconds") != 180
            or lineage.get("clip_duration_seconds") != 60
            or lineage.get("timeline") != "clip_relative"
            or lineage.get("media_sha256") != MEDIA_SHA256):
        raise ValueError("Only the exact authorized 180..240s Italian audio lineage is executable")


def validate_source(source: dict, lineage: dict) -> None:
    from benchmarks.multilingual_contract import validate_source as validate_multilingual_source

    validate_multilingual_source(source)
    validate_lineage(lineage)
    if (source.get("kind") != "transcript" or source.get("language") != "it"
            or source.get("contract_version") != CONTRACT_VERSION
            or source.get("input_provenance") not in {"asr_v1", "asr_experimental"}
            or source.get("source_quality_tier") != "media_derived_asr_unverified"
            or source.get("audio_lineage") != lineage
            or not isinstance(source.get("canonical_text"), str)
            or not source["canonical_text"].strip()
            or source.get("text") != source["canonical_text"]):
        raise ValueError("Expected exact media-derived Italian source, never a reviewed reference")
    identity = source.get("source_identity")
    if (not isinstance(identity, dict) or set(identity) - {"sha256", "size_bytes", "sample_id"}
            or not isinstance(identity.get("sha256"), str) or len(identity["sha256"]) != 64):
        raise ValueError("Source identity must be hash-only recognition provenance")
    if any(key in source for key in ("reference", "references", "review_notes", "corrections", "glossary")):
        raise ValueError("Reference payloads are outside inference input contracts")


def validate_units(frozen: dict, source: dict, transcript_sha256: str) -> list[dict]:
    if (frozen.get("kind") != "frozen_translation_units"
            or frozen.get("contract_version") != CONTRACT_VERSION
            or frozen.get("language") != "it" or frozen.get("strategy") != "bounded"
            or frozen.get("transcript_sha256") != transcript_sha256
            or frozen.get("source_sha256") != source["source_identity"]["sha256"]
            or frozen.get("canonical_text") != source["canonical_text"]
            or frozen.get("audio_lineage") != source["audio_lineage"]):
        raise ValueError("Frozen Italian unit identity differs from exact source/audio")
    units, cursor, seen = frozen.get("units"), 0, set()
    if not isinstance(units, list) or not units:
        raise ValueError("Translation needs explicit frozen units")
    canonical = source["canonical_text"]
    for unit in units:
        span = unit.get("owned_char_span")
        if (not isinstance(span, list) or len(span) != 2
                or any(not isinstance(n, int) or isinstance(n, bool) for n in span)
                or span[0] != cursor or not cursor < span[1] <= len(canonical)
                or unit.get("text") != canonical[slice(*span)]
                or not isinstance(unit.get("unit_id"), str) or unit["unit_id"] in seen):
            raise ValueError("Frozen units must own exact complete ordered source characters")
        seen.add(unit["unit_id"])
        cursor = span[1]
    if cursor != len(canonical):
        raise ValueError("Frozen units omit source characters")
    return units


def _read_units(path: Path, transcript_path: Path) -> list[dict]:
    """Use the shared frozen contract in both host and worker validation."""
    from benchmarks.frozen_translation import read_frozen_units

    frozen = _read(path)
    configuration = frozen.get("configuration") or {}
    spec = {"contract_version": CONTRACT_VERSION, "strategy": "bounded", "route": "direct",
            "targets": ["en", "bg"], "frozen_units_sha256": _hash(path),
            "max_chars": configuration.get("max_chars"),
            "block_seconds": configuration.get("max_seconds"),
            "gap_seconds": configuration.get("gap_seconds"),
            "context_units": configuration.get("context_units"),
            "min_chars": configuration.get("min_chars"),
            "target_chars": configuration.get("target_chars")}
    units = read_frozen_units(path, transcript_path, spec)
    validate_units(frozen, _read(transcript_path), _hash(transcript_path))
    return units


def _models(mode: str) -> tuple[dict, Path, dict]:
    asr = _read(ASR_PLAN)
    if mode == "translation":
        preparation = _read(TRANSLATION_PLAN)
        model = copy.deepcopy(preparation["models"]["eurollm"])
        model["identity"] = model["historical_model_identity"]
        plan_identity = {"path": str(TRANSLATION_PLAN.resolve()), "sha256": _hash(TRANSLATION_PLAN)}
        expected_image = EUROLLM_IMAGE
    else:
        model = copy.deepcopy(next(j["model"] for j in asr["jobs"] if j["configuration"]["backend"] == "whisper"))
        plan_identity = {"path": str(ASR_PLAN.resolve()), "sha256": _hash(ASR_PLAN)}
        expected_image = WHISPER_IMAGE
    if model["image_id"] != expected_image:
        raise ValueError("Historical pinned image identity changed")
    return model, Path(asr["torch_cache"]), plan_identity


def _code_inputs() -> list[tuple[Path, str]]:
    root = Path(__file__).resolve().parent
    # Narrow file mounts, never the workspace, datasets, review material or caches.
    return [(root / "__init__.py", "/runtime/benchmarks/__init__.py"),
            (root / "forced_alignment.py", "/runtime/benchmarks/forced_alignment.py"),
            (root / "translation_backends.py", "/runtime/benchmarks/translation_backends.py"),
            (root / "model_telemetry.py", "/runtime/benchmarks/model_telemetry.py"),
            (root / "artifacts.py", "/runtime/benchmarks/artifacts.py"),
            (root / "frozen_translation.py", "/runtime/benchmarks/frozen_translation.py"),
            (root / "dialogue.py", "/runtime/benchmarks/dialogue.py"),
            (root / "multilingual_contract.py", "/runtime/benchmarks/multilingual_contract.py")]


def _output_root(output_root: Path) -> Path:
    """Allow sibling stages in an unfinished pilot, never append to a finalized run."""
    root = output_root.resolve()
    storage = Path("data/benchmarks/phase50-20261130").resolve()
    if not root.is_relative_to(storage):
        raise ValueError("Runtime outputs must remain in exact new Phase 5 application storage")
    for parent in (root, *root.parents):
        if parent == storage:
            break
        if parent.is_file() or (parent / "manifest.json").exists():
            raise ValueError("Runtime outputs cannot append to input files or finalized artifact directories")
    return root


def docker_command(contract: dict, directory: Path, model: dict, torch_cache: Path) -> list[str]:
    command = ["docker", "run", "--rm", "--name", contract["container_name"], "--gpus", "all",
        "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,exec,size=1g",
        "--memory=16g", "--memory-swap=16g", "--cpus=4", "--security-opt", "label=disable",
        "--user", f"{os.getuid()}:{os.getgid()}"]
    env = {"HOME": "/tmp", "HF_HOME": "/tmp/huggingface", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "TORCH_HOME": "/torch-cache", "OMP_NUM_THREADS": "4", "PYTHONPATH": "/runtime:/app",
           "TARGET_LANGUAGES": "en,bg", "PREFERRED_AUDIO_LANGUAGE": "en,fr,it,es,ja,de"}
    for key, value in env.items():
        command.extend(["-e", f"{key}={value}"])
    mounts = [(directory / "worker-source.py", "/worker.py", True),
              (directory / "contract.json", "/input/contract.json", True),
              (Path(contract["audio"]["path"]), "/input/audio.wav", True),
              (torch_cache, "/torch-cache", True), (directory / "output", "/output", False)]
    for field, destination in (("transcript", "/input/transcript.json"), ("frozen_units", "/input/units.json")):
        if contract.get(field):
            mounts.append((Path(contract[field]["path"]), destination, True))
    for item in contract["runtime_code"]:
        mounts.append((Path(item["snapshot_path"]), item["destination"], True))
    for name in model["identity"]["files"]:
        path = (Path(model["model_path"]) / name).resolve(strict=True)
        mounts.append((path, "/model/" + name, True))
    for host, destination, readonly in mounts:
        if "," in str(host) or "," in destination:
            raise ValueError("Docker bind paths cannot contain commas")
        command.extend(["--mount", f"type=bind,src={host},dst={destination}" + (",readonly" if readonly else "")])
    entrypoint = "python" if contract["mode"] == "translation" else "/app/.venv/bin/python"
    command.extend(["--entrypoint", entrypoint, model["image_id"], "/worker.py", "--worker",
                    "/input/contract.json", "--output-root", "/output"])
    return command


def _worker_runtime(contract: dict) -> dict:
    packages = ["torch", "transformers", "bitsandbytes"] if contract["mode"] == "translation" else ["torch", "stable-ts-whisperless", "faster-whisper", "ctranslate2"]
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "packages": versions, "worker_sha256": _hash(Path(__file__)),
            "image_id_from_contract": contract["actual_image_id"],
            "runtime_code": contract["runtime_code"]}


def _forced(source: dict, contract: dict, output: Path, report: dict) -> None:
    import stable_whisper
    from benchmarks.forced_alignment import ALIGN_OPTIONS, bind_native_words
    options = dict(ALIGN_OPTIONS, language="it")
    report["configuration"] = options
    started = time.perf_counter()
    model = stable_whisper.load_faster_whisper("/model", device="cuda", compute_type="float16",
        cpu_threads=4, num_workers=1, local_files_only=True)
    report["loading_seconds"] = time.perf_counter() - started
    try:
        report["observed_model"] = {"device": str(model.model.device), "compute_type": str(model.model.compute_type)}
        if report["observed_model"] != {"device": "cuda", "compute_type": "float16"}:
            raise RuntimeError("Observed alignment precision differs from CUDA float16")
        def forbidden(*args, **kwargs):
            raise RuntimeError("No recognition is authorized in supplied-text alignment")
        for name in ("transcribe", "transcribe_original", "transcribe_stable"):
            setattr(model, name, forbidden)
        started = time.perf_counter()
        result = model.align("/input/audio.wav", source["canonical_text"], **options)
        report["work_seconds"] = time.perf_counter() - started
        if result is None:
            raise RuntimeError("Alignment returned no native result")
        native = result.to_dict()
        _write(output / "native-result.json", {"schema_version": 1, "kind": "native_stable_ts_alignment", "native": native})
        report.update(bind_native_words(source["canonical_text"], native, 60))
        report["canonical_text"] = source["canonical_text"]
        report["canonical_text_sha256"] = hashlib.sha256(source["canonical_text"].encode()).hexdigest()
        report["operational_success"] = not report["unmatched_source_text"]
        report["transcription_or_translation"] = False
        report["timing_provenance"] = "supplied-text forced-alignment estimate; not verified acoustic truth"
        report["source_timing_kind"] = "forced_alignment_estimate"
        report["native_token_frame_alignments"] = None
        report["native_token_frame_alignments_unavailable_reason"] = "Public stable-ts result retains native word token IDs and probabilities, not low-level CT2 token-frame posteriors"
    finally:
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        report["model_released"] = True


def _translation(source: dict, units: list[dict], contract: dict, output: Path, report: dict, factory=None) -> None:
    from benchmarks.translation_backends import TranslationBackend
    backend = (factory or TranslationBackend)("eurollm", Path("/model"), {
        "device": "cuda", "strategy": "bounded", "max_new_tokens": 512,
        "repetition_penalty": 1.0})
    report["configuration"] = {"backend": "eurollm", "route": "direct", "targets": ["en", "bg"],
        "strategy": "bounded", "max_new_tokens": 512, "repetition_penalty": 1.0,
        "context_prompt_used": False}
    try:
        started = time.perf_counter()
        backend.load()
        report["loading_seconds"] = time.perf_counter() - started
        report["observed_model"] = backend.observed_settings
        quantization = (backend.observed_settings or {}).get("quantization") or {}
        if not (quantization.get("load_in_4bit") is True
                and quantization.get("bnb_4bit_quant_type") == "nf4"
                and quantization.get("bnb_4bit_use_double_quant") is True
                and quantization.get("bnb_4bit_compute_dtype") == "float16"):
            raise RuntimeError("Actual loaded EuroLLM precision differs from NF4 double-quantization/FP16 compute")
        report["targets"] = {}
        work = time.perf_counter()
        for target in ("en", "bg"):
            started = time.perf_counter()
            document = {"schema_version": 1, "kind": "translation", "contract_version": CONTRACT_VERSION,
                "source_language": "it", "language": target, "method": "eurollm", "strategy": "bounded",
                "route": "direct", "source_transcript_sha256": contract["transcript"]["sha256"],
                "frozen_units_sha256": contract["frozen_units"]["sha256"],
                "source_identity": source["source_identity"], "audio_lineage": contract["audio_lineage"], "units": []}
            for unit in units:
                tick = time.perf_counter()
                result = backend.translate(unit, "it", target)
                raw = result["raw_output"]
                row = {"unit_id": unit["unit_id"], "source_ids": unit.get("source_ids", []),
                    "start": unit.get("start"), "end": unit.get("end"), "source_text": unit["text"],
                    "text": raw, "raw_output": raw, "generation": result["generation"],
                    "translation_seconds": time.perf_counter() - tick,
                    "source_ownership": {key: unit[key] for key in ("owned_char_span", "source_spans", "recognition_unit_ids", "timing") if key in unit}}
                document["units"].append(row)
                _write(output / f"translation.{target}.json", document)
            complete = len(document["units"]) == len(units) and all(isinstance(row["text"], str) and row["text"].strip() for row in document["units"])
            report["targets"][target] = {"translation_seconds": time.perf_counter() - started,
                "owned_unit_count": len(units), "output_unit_count": len(document["units"]),
                "structural_completeness": complete,
                "semantic_accuracy_verified": False}
            if not complete:
                raise RuntimeError("Missing or empty owned translation output")
        report["work_seconds"] = time.perf_counter() - work
        report["operational_success"] = True
    finally:
        backend.close()
        report["model_released"] = True


def _native(contract: dict, output: Path, report: dict) -> None:
    import stable_whisper
    import transcription.model as baked
    from benchmarks.forced_alignment import bind_native_words
    report["baked_v1_transcription_source"] = {"path": inspect.getfile(baked), "sha256": _hash(Path(inspect.getfile(baked)))}
    started = time.perf_counter()
    model = stable_whisper.load_faster_whisper("/model", device="cuda", compute_type="float16",
        cpu_threads=4, num_workers=1, local_files_only=True)
    report["loading_seconds"] = time.perf_counter() - started
    try:
        report["observed_model"] = {"device": str(model.model.device), "compute_type": str(model.model.compute_type)}
        if report["observed_model"] != {"device": "cuda", "compute_type": "float16"}:
            raise RuntimeError("Observed native recognition precision differs from fixed condition")
        kwargs = {"beam_size": 5, "vad": True, "verbose": None, "language": "it"}
        report["configuration"] = kwargs
        started = time.perf_counter()
        result = model.transcribe("/input/audio.wav", **kwargs)
        report["work_seconds"] = time.perf_counter() - started
        native = copy.deepcopy(result.to_dict())
        _write(output / "native-result.json", {"schema_version": 1, "kind": "native_stable_ts_recognition", "native": native})
        canonical = " ".join(segment["text"].strip() for segment in native["segments"])
        report["canonical_text"] = canonical
        report["canonical_text_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
        report.update(bind_native_words(canonical, native, 60))
        for word in report['words']:
            word['timing_provenance'] = 'Native Whisper recognition estimate before reading-duration adjustment; not independently verified'
        report["native_segments"] = native["segments"]
        report["transcript"] = {"language": "it", "canonical_text": canonical, "text": canonical,
            "segments": [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in native["segments"]]}
        adjuster = object.__new__(baked.FasterWhisperModel)
        adjuster._adjust_timings(result)
        report["adjusted_segments"] = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in result.segments]
        report["native_result_captured_before_reading_adjustment"] = True
        report["timing_provenance"] = "native Whisper recognition estimate before V1 reading-duration adjustment"
        report["source_timing_kind"] = "native_recognition_word"
        # Recognition success and suitability of saved word timing are separate.
        # The integrated caller can fall back to supplied-text alignment without
        # repeating ASR when this mapping is incomplete or suspicious.
        report["operational_success"] = bool(canonical.strip())
    finally:
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        report["model_released"] = True


def worker(contract_path: Path, output: Path) -> None:
    wall = time.perf_counter()
    contract = _read(contract_path)
    report = {"schema_version": 1, "kind": "integrated_gpu_stage", "version": VERSION,
              "status": "running", "mode": contract["mode"], "contract": contract,
              "source_language": "it", "error": None, "semantic_accuracy_verified": False,
              "source_identity": contract.get("transcript"), "audio_identity": contract["audio"],
              "audio_lineage": contract["audio_lineage"]}
    try:
        if contract.get("version") != VERSION or contract["mode"] not in MODES:
            raise ValueError("Unknown integrated worker contract")
        validate_lineage(contract["audio_lineage"])
        if _hash(Path("/input/audio.wav")) != contract["audio"]["sha256"] or contract["audio"]["sha256"] != AUDIO_SHA256:
            raise ValueError("Authorized audio bytes changed")
        for entry in contract["runtime_code"]:
            if _hash(Path(entry["destination"])) != entry["sha256"]:
                raise ValueError("Mounted worker dependency changed")
        source = None
        if contract.get("transcript"):
            if _hash(Path("/input/transcript.json")) != contract["transcript"]["sha256"]:
                raise ValueError("Exact source bytes changed")
            source = _read(Path("/input/transcript.json"))
            validate_source(source, contract["audio_lineage"])
        report["runtime"] = _worker_runtime(contract)
        if contract["mode"] == "forced_alignment":
            _forced(source, contract, output, report)
        elif contract["mode"] == "translation":
            if _hash(Path("/input/units.json")) != contract["frozen_units"]["sha256"]:
                raise ValueError("Exact frozen-unit bytes changed")
            units = _read_units(Path("/input/units.json"), Path("/input/transcript.json"))
            _translation(source, units, contract, output, report)
        else:
            _native(contract, output, report)
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", operational_success=False,
            error={"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
        raise
    finally:
        report["worker_wall_seconds"] = time.perf_counter() - wall
        report["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        report["process_gpu_memory_mib"] = None
        report["process_gpu_memory_unavailable_reason"] = "Private Docker PID namespace does not expose a verified NVIDIA host-process mapping"
        _write(output / "report.json", report)


@contextmanager
def _locks():
    with Path("data/benchmarks/.asr-batch.lock").open("a") as asr, Path("data/benchmarks/.translation-execution.lock").open("a") as translation:
        for lock in (asr, translation):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another benchmark owns an established sequential GPU lock") from error
        yield


def execute_stage(mode: str, *, audio_path: Path, transcript_path: Path | None = None,
                  frozen_units_path: Path | None = None, output_root: Path, lineage: dict) -> Path:
    """Execute one bounded stage; never choose artifacts by recency or modify inputs."""
    from .artifacts import file_identity
    from .telemetry import available_ram_bytes, supervise
    started = time.perf_counter()
    if mode not in MODES:
        raise ValueError("Unknown integrated runtime mode")
    validate_lineage(lineage)
    audio = file_identity(audio_path)
    if audio["sha256"] != AUDIO_SHA256:
        raise ValueError("The original authorized extracted audio hash is required")
    source_identity = file_identity(transcript_path) if transcript_path else None
    if mode == "whisper_native":
        if transcript_path or frozen_units_path:
            raise ValueError("Fresh recognition receives audio only")
    else:
        if source_identity is None:
            raise ValueError("Supplied-text stages need an exact original-language transcript")
        source = _read(Path(source_identity["path"]))
        validate_source(source, lineage)
    units_identity = file_identity(frozen_units_path) if frozen_units_path else None
    if mode == "translation":
        if units_identity is None:
            raise ValueError("Translation requires frozen bounded source units")
        _read_units(Path(units_identity["path"]), Path(source_identity["path"]))
    elif frozen_units_path:
        raise ValueError("Only translation may receive frozen units")
    root = _output_root(output_root)
    model, torch_cache, plan = _models(mode)
    hashing = time.perf_counter()
    for name, identity in model["identity"]["files"].items():
        path = (Path(model["model_path"]) / name).resolve(strict=True)
        if _hash(path) != identity["sha256"] or path.stat().st_size != identity["size_bytes"]:
            raise ValueError("Cached immutable model asset changed")
    hashing_seconds = time.perf_counter() - hashing
    root.mkdir(parents=True, exist_ok=True)
    directory = root / (mode.replace("_", "-") + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:10])
    directory.mkdir()
    (directory / "output").mkdir()
    (directory / "runtime-code").mkdir()
    shutil.copyfile(__file__, directory / "worker-source.py")
    code = []
    for index, (path, destination) in enumerate(_code_inputs()):
        snapshot = directory / "runtime-code" / (str(index) + "-" + path.name)
        shutil.copyfile(path, snapshot)
        code.append({"source_path": str(path), "snapshot_path": str(snapshot), "destination": destination,
                     "sha256": _hash(snapshot)})
    contract = {"schema_version": 1, "kind": "integrated_runtime_contract", "version": VERSION,
        "contract_version": CONTRACT_VERSION, "mode": mode, "sample_id": "elisa-s02e01-180-240",
        "audio": audio, "transcript": source_identity, "frozen_units": units_identity,
        "audio_lineage": lineage, "model": model["identity"], "actual_image_id": model["image_id"],
        "plan": plan, "runtime_code": code, "worker_sha256": _hash(directory / "worker-source.py"),
        "container_name": "ssg-integrated-" + uuid4().hex[:12], "no_references_mounted": True,
        "model_asset_hashing_seconds": hashing_seconds}
    _write(directory / "contract.json", contract)
    command = docker_command(contract, directory, model, torch_cache)
    _write(directory / "command.json", {"schema_version": 1, "command": command})
    execution = {"schema_version": 1, "kind": "integrated_stage_execution", "status": "pending",
        "mode": mode, "actual_image_id": model["image_id"], "model_asset_hashing_seconds": hashing_seconds}
    try:
        with _locks():
            ram = available_ram_bytes()
            if ram is None or ram < 8192 * 1024**2:
                raise RuntimeError("Host RAM reserve cannot be met")
            free = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True).stdout
            if not free.strip() or min(float(row) for row in free.splitlines()) < 2048:
                raise RuntimeError("GPU free-memory reserve cannot be met")
            if shutil.disk_usage(directory).free < 10 * 1024**3:
                raise RuntimeError("Disk reserve cannot be met")
            observed = subprocess.run(["docker", "image", "inspect", model["image_id"], "--format", "{{.Id}}"], check=True, capture_output=True, text=True).stdout.strip()
            if observed != model["image_id"]:
                raise RuntimeError("Actual Docker image differs from pinned immutable identity")
            execution["initial_available_ram_bytes"] = ram
            execution["initial_device_free_memory_mib"] = [float(row) for row in free.splitlines()]
            with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
                process = subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True)
                resources = supervise(process, directory, min_available_ram_mib=8192, min_free_disk_gib=10, min_free_vram_mib=2048)
            execution["resources"] = resources
            resources["peak_process_gpu_memory_mib"] = None
            resources["process_gpu_memory_error"] = "Docker PID mapping unavailable; separate whole-device measurements include other services"
            resources["peak_process_tree_rss_scope"] = "Host Docker client only; actual application worker high-water RSS is in output/report.json"
            execution["returncode"] = process.wait()
            if resources["guard_error"] or execution["returncode"]:
                raise RuntimeError(resources["guard_error"] or "Integrated stage container failed")
            result = _read(directory / "output/report.json")
            if result.get("status") != "complete" or not result.get("operational_success"):
                raise RuntimeError("Stage output is incomplete or exact ownership failed")
            execution["status"] = "complete"
    except Exception as error:
        execution.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        subprocess.run(["docker", "rm", "-f", contract["container_name"]], capture_output=True, check=False)
        execution["complete_stage_wall_seconds_including_asset_hashing"] = time.perf_counter() - started
        _write(directory / "execution.json", execution)
        _write(directory / "manifest.json", {"schema_version": 1, "kind": "integrated_stage_manifest",
            "files": {str(path.relative_to(directory)): _hash(path) for path in sorted(directory.rglob("*"))
                      if path.is_file() and path.name != "manifest.json"}})
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    worker(args.worker, args.output_root)


if __name__ == "__main__":
    main()
