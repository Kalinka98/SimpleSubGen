"""Bounded supplied-English acoustic alignment; never transcription or translation.

The worker is mounted as a single read-only file in the existing Whisper image.
Only explicit audio, English text and model assets enter that container.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import re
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

VERSION = "cached-whisper-supplied-text-v1"
SCENES = ("groundhog-day-02", "severance-01", "severance-02",
          "the-hateful-eight-03", "world-war-z-03")
FEASIBILITY = Path("data/benchmarks/phase41-20261129/source-acoustic-feasibility-20261129T221018-66c9c3b5ede3/report.json")
PLAN = Path("data/benchmarks/datasets/expanded-asr-20261128/batch-plan.v2.json")
ALIGN_OPTIONS = {"language": "en", "token_step": 100, "remove_instant_words": False,
    "original_split": False, "word_dur_factor": None, "max_word_dur": None,
    "nonspeech_skip": None, "fast_mode": False, "suppress_silence": False,
    "vad": False, "regroup": False, "stream": False, "verbose": None}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def bind_native_words(canonical: str, native: dict, duration: float) -> dict:
    """Map exact native word bytes after documented one-character whitespace replacement.

    No fuzzy spelling repair, searching across omitted lexical text, or invented
    timestamp records. Native leading spaces are separators, not source words.
    """
    normalized = re.sub(r"\s", " ", canonical)
    cursor, words, used = 0, [], set()
    previous_end = None
    for segment_index, segment in enumerate(native.get("segments", [])):
        for word_index, word in enumerate(segment.get("words", [])):
            text = word["word"].strip()
            position = normalized.find(text, cursor) if text else -1
            span = None
            if position >= 0 and not normalized[cursor:position].strip():
                span = [position, position + len(text)]
                cursor = span[1]
                used.update(range(*span))
            flags = []
            start, end = word.get("start"), word.get("end")
            valid = all(isinstance(t, (float, int)) and not isinstance(t, bool)
                        and math.isfinite(t) for t in (start, end))
            if not valid:
                flags.append("invalid_native_interval")
            else:
                if end == start:
                    flags.append("zero_duration")
                if end < start:
                    flags.append("negative_duration")
                if start < 0 or end > duration:
                    flags.append("outside_audio_window")
                if end - start > 3:
                    flags.append("longer_than_three_seconds_diagnostic")
                if previous_end is not None and start < previous_end:
                    flags.append("overlap_or_nonmonotonic_native_interval")
                previous_end = end
            if span is None:
                flags.append("unmatched_native_text")
            words.append({"word_id": len(words), "native_segment_index": segment_index,
                "native_word_index": word_index, "canonical_char_span": span,
                "source_text": canonical[slice(*span)] if span else None,
                "start": start, "end": end, "start_seconds": start, "end_seconds": end,
                "probability": word.get("probability"),
                "tokens": word.get("tokens"), "native_record": word, "flags": flags,
                "timing_provenance": "Whisper forced-alignment estimate; not independently verified"})
    unmatched = []
    for match in re.finditer(r"\S+", canonical):
        if any(index not in used for index in range(*match.span())):
            unmatched.append({"canonical_char_span": list(match.span()), "text": match.group()})
    return {"words": words, "unmatched_source_text": unmatched,
            "transformation": "stable-ts replaces each whitespace character with one ASCII space and may prepend a separator; original canonical offsets retained",
            "mapped_source_nonwhitespace_characters": sum(not canonical[i].isspace() for i in used),
            "source_nonwhitespace_characters": sum(not c.isspace() for c in canonical),
            "zero_duration_words": sum("zero_duration" in w["flags"] for w in words),
            "suspicious_words": sum(bool(w["flags"]) for w in words)}


def _runtime() -> dict:
    import ctranslate2
    import faster_whisper
    import stable_whisper
    import stable_whisper.alignment
    import stable_whisper.non_whisper.alignment
    import stable_whisper.whisper_word_level.faster_whisper

    sources = []
    for module in (stable_whisper, stable_whisper.alignment,
                   stable_whisper.non_whisper.alignment,
                   stable_whisper.whisper_word_level.faster_whisper,
                   sys.modules["faster_whisper.transcribe"],
                   sys.modules["faster_whisper.tokenizer"]):
        path = Path(inspect.getfile(module))
        sources.append({"module": module.__name__, "path": str(path), "sha256": _hash(path)})
    if not hasattr(ctranslate2.models.Whisper, "align") or not hasattr(faster_whisper.WhisperModel, "find_alignment"):
        raise RuntimeError("Pinned runtime has no expected existing-checkpoint alignment methods")
    return {"python": sys.version, "packages": {name: importlib.metadata.version(name)
            for name in ("torch", "stable-ts-whisperless", "faster-whisper", "ctranslate2")},
            "actual_imported_sources": sources,
            "align_signature": str(inspect.signature(stable_whisper.alignment.align)),
            "worker_sha256": _hash(Path(__file__))}


def worker(contract_path: Path, output: Path) -> None:
    """Container entry point. Supplied text goes only to model.align()."""
    wall = time.perf_counter()
    contract = json.loads(contract_path.read_text())
    report = {"schema_version": 1, "kind": "source_forced_alignment", "version": VERSION,
              "status": "running", "sample_id": contract["sample_id"], "contract": contract,
              "configuration": ALIGN_OPTIONS, "error": None,
              "transcription_or_translation": False, "semantic_accuracy_verified": False}
    try:
        source_path, audio_path = Path("/input/transcript.json"), Path("/input/audio.wav")
        if _hash(source_path) != contract["transcript"]["sha256"] or _hash(audio_path) != contract["audio"]["sha256"]:
            raise ValueError("Exact frozen English/audio identity mismatch")
        source = json.loads(source_path.read_text())
        canonical = source["canonical_text"]
        if source["text"] != canonical or source.get("language") != "en" or source.get("sample_id") != contract["sample_id"]:
            raise ValueError("Supplied source is not the exact frozen English scene")
        report["runtime"] = _runtime()
        report["canonical_text"] = canonical
        report["canonical_text_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        report["frozen_english_identity"] = contract["transcript"]
        report["source_segments"] = source["segments"]
        report["source_identity"] = source["source_identity"]
        report["source_quality_tier_unchanged"] = source["source_quality_tier"]
        _write(output / "report.json", report)
        import stable_whisper

        loading = time.perf_counter()
        model = stable_whisper.load_faster_whisper("/model", device="cuda", compute_type="float16",
                                                  cpu_threads=4, num_workers=1, local_files_only=True)
        report["loading_seconds"] = time.perf_counter() - loading
        report["observed_model"] = {"class": type(model).__module__ + "." + type(model).__name__,
            "device": str(model.model.device), "compute_type": str(model.model.compute_type),
            "device_index": model.model.device_index,
            "alignment_heads_from_cached_config": json.loads(Path("/model/config.json").read_text()).get("alignment_heads"),
            "actual_align_method": str(inspect.signature(model.align)),
            "actual_align_words_method": str(inspect.signature(model.align_words))}
        if report["observed_model"]["device"] != "cuda" or report["observed_model"]["compute_type"] != "float16":
            raise RuntimeError("Actual compute differs from fixed CUDA float16 condition")
        def forbidden_transcription(*args, **kwargs):
            raise RuntimeError("Transcription is outside the forced-alignment contract")
        for name in ("transcribe", "transcribe_original", "transcribe_stable"):
            setattr(model, name, forbidden_transcription)
        report["transcription_entry_points_blocked"] = ["transcribe", "transcribe_original", "transcribe_stable"]
        alignment = time.perf_counter()
        result = model.align(str(audio_path), canonical, **ALIGN_OPTIONS)
        report["alignment_seconds"] = time.perf_counter() - alignment
        if result is None:
            raise RuntimeError("Supplied-text alignment returned no native result")
        native = result.to_dict()
        _write(output / "native-result.json", {"schema_version": 1, "kind": "native_stable_ts_alignment", "native": native})
        report["native_result"] = {"path": "native-result.json", "sha256": _hash(output / "native-result.json")}
        report.update(bind_native_words(canonical, native, contract["duration_seconds"]))
        report["source_hazards"] = contract["source_hazards"]
        report["status"] = "complete"
        report["operational_success"] = not report["unmatched_source_text"]
        report["limitations"] = ["Forced alignment can time nonspoken supplied text; timing plausibility is not verified accuracy.",
            "Native probabilities are retained and are not calibrated alignment confidence.",
            "Zero-duration, long, clipped and disputed wording remain unrepaired."]
    except Exception as error:
        report["status"] = "failed"
        report["operational_success"] = False
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        raise
    finally:
        report["wall_seconds"] = time.perf_counter() - wall
        report["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        _write(output / "report.json", report)


def docker_command(contract: dict, directory: Path, model: dict, torch_cache: Path) -> list[str]:
    command = ["docker", "run", "--rm", "--name", contract["container_name"], "--gpus", "all",
        "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,exec,size=1g",
        "--memory=16g", "--memory-swap=16g", "--cpus=4", "--security-opt", "label=disable",
        "--user", f"{os.getuid()}:{os.getgid()}"]
    for key, value in {"HOME": "/tmp", "HF_HOME": "/tmp/huggingface", "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                       "TORCH_HOME": "/torch-cache", "OMP_NUM_THREADS": "4"}.items():
        command.extend(["-e", f"{key}={value}"])
    mounts = [(str(Path(__file__).resolve()), "/worker.py", True),
              (contract["audio"]["path"], "/input/audio.wav", True),
              (contract["transcript"]["path"], "/input/transcript.json", True),
              (str(directory / "contract.json"), "/input/contract.json", True),
              (str(torch_cache), "/torch-cache", True),
              (str(directory / "output"), "/output", False)]
    for name in model["identity"]["files"]:
        mounts.append((str((Path(model["model_path"]) / name).resolve(strict=True)), "/model/" + name, True))
    for host, destination, readonly in mounts:
        if "," in host or "," in destination:
            raise ValueError("Docker bind paths must not contain commas")
        command.extend(["--mount", f"type=bind,src={host},dst={destination}" + (",readonly" if readonly else "")])
    command.extend(["--entrypoint", "/app/.venv/bin/python", model["image_id"],
                    "/worker.py", "--worker", "/input/contract.json", "--output-root", "/output"])
    return command


@contextmanager
def _sequential_lock():
    with Path("data/benchmarks/.asr-batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another ASR job owns the established sequential lock") from error
        yield


def execute(sample_id: str, output_root: Path) -> Path:
    from .artifacts import file_identity
    from .telemetry import available_ram_bytes, supervise

    if sample_id not in SCENES:
        raise ValueError("Only the five explicitly authorized development scenes are allowed")
    feasibility = json.loads(FEASIBILITY.read_text())
    scene = next(item for item in feasibility["scenes"] if item["sample_id"] == sample_id)
    plan = json.loads(PLAN.read_text())
    if _hash(PLAN) != feasibility["bindings"]["asr_plan"]["sha256"]:
        raise ValueError("Pinned ASR plan identity changed")
    model = next(job["model"] for job in plan["jobs"] if job["configuration"]["backend"] == "whisper")
    for identity in (scene["audio"], scene["origin"], scene["frozen_english_transcript"]):
        if _hash(Path(identity["path"])) != identity["sha256"]:
            raise ValueError("Exact authorized audio/English/origin input changed")
    for name, identity in model["identity"]["files"].items():
        if _hash(Path(model["model_path"]) / name) != identity["sha256"]:
            raise ValueError("Existing cached Whisper model bytes changed")
    root = output_root.resolve()
    storage = Path("data/benchmarks/phase42-20261130").resolve()
    if not root.is_relative_to(storage):
        raise ValueError("Forced-alignment artifacts must remain under new Phase 4.2 storage")
    root.mkdir(parents=True, exist_ok=True)
    directory = root / ("forced-alignment-" + sample_id + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:10])
    directory.mkdir()
    (directory / "output").mkdir()
    hazards = []
    if sample_id == "groundhog-day-02":
        hazards.append({"kind": "disputed_wording", "description": "Existing ate/hate dispute; exact frozen ate wording retained without correction."})
    if sample_id == "world-war-z-03":
        hazards.append({"kind": "clipped_final_sentence", "description": "Frozen final 'I have ' cue ends at clip boundary; alignment does not complete missing speech."})
    contract = {"schema_version": 1, "kind": "supplied_source_acoustic_contract", "version": VERSION,
        "sample_id": sample_id, "transcript": scene["frozen_english_transcript"], "audio": scene["audio"],
        "origin": scene["origin"], "media_lineage": scene["media_identity_from_origin"],
        "original_reviewed_source_identity": scene["original_reviewed_english_source_identity"],
        "duration_seconds": scene["media_identity_from_origin"]["clip_duration_seconds"],
        "model": model["identity"], "actual_image_id": model["image_id"],
        "container_name": "ssg-forced-align-" + uuid4().hex[:12],
        "source_hazards": hazards, "configuration": ALIGN_OPTIONS,
        "feasibility": file_identity(FEASIBILITY), "worker": file_identity(Path(__file__)),
        "no_bulgarian_or_corrections_mounted": True}
    _write(directory / "contract.json", contract)
    shutil.copyfile(__file__, directory / "worker-source.py")
    command = docker_command(contract, directory, model, Path(plan["torch_cache"]))
    _write(directory / "command.json", {"schema_version": 1, "command": command})
    started = time.perf_counter()
    execution = {"schema_version": 1, "kind": "forced_alignment_execution", "status": "pending",
        "image_id": model["image_id"], "guards": plan["guards"], "sample_id": sample_id}
    try:
        with _sequential_lock():
            available = available_ram_bytes()
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 check=True, capture_output=True, text=True)
            if available is None or available < 8192 * 1024**2:
                raise RuntimeError("Host available RAM reserve cannot be met")
            if not gpu.stdout.strip() or min(float(row) for row in gpu.stdout.splitlines()) < 2048:
                raise RuntimeError("GPU free-memory reserve cannot be met")
            if shutil.disk_usage(directory).free < 10 * 1024**3:
                raise RuntimeError("Disk reserve cannot be met")
            observed = subprocess.run(["docker", "image", "inspect", model["image_id"], "--format", "{{.Id}}"],
                                      check=True, capture_output=True, text=True).stdout.strip()
            if observed != model["image_id"]:
                raise RuntimeError("Actual Docker image does not match pinned ID")
            execution["initial_available_ram_bytes"] = available
            execution["initial_gpu_free_mib"] = [float(row) for row in gpu.stdout.splitlines()]
            with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
                process = subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True)
                resources = supervise(process, directory, min_available_ram_mib=8192,
                                      min_free_disk_gib=10, min_free_vram_mib=2048)
            execution["resources"] = resources
            # A Docker client is not the container process's parent on the host.
            resources["peak_process_gpu_memory_mib"] = None
            resources["process_gpu_memory_error"] = "Docker host PID mapping unavailable; device memory is separately sampled, actual worker RSS saved inside container"
            resources["peak_process_tree_rss_scope"] = "Host Docker client tree only; use worker peak_process_rss_bytes for the application"
            execution["returncode"] = process.wait()
            if resources["guard_error"] or execution["returncode"]:
                raise RuntimeError(resources["guard_error"] or "Forced-alignment container exited unsuccessfully")
            result = json.loads((directory / "output/report.json").read_text())
            if result["status"] != "complete" or not result["operational_success"]:
                raise RuntimeError("Result incomplete or exact source mapping failed; do not continue other scenes")
            execution["status"] = "complete"
    except Exception as error:
        execution.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        subprocess.run(["docker", "rm", "-f", contract["container_name"]], capture_output=True, check=False)
        execution["wall_seconds_excluding_fingerprinting"] = time.perf_counter() - started
        _write(directory / "execution.json", execution)
        _write(directory / "manifest.json", {"schema_version": 1, "kind": "forced_alignment_manifest",
            "files": {str(path.relative_to(directory)): _hash(path) for path in sorted(directory.rglob("*"))
                      if path.is_file() and path.name != "manifest.json"}})
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id", choices=SCENES)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.output_root)
    elif args.sample_id:
        print(execute(args.sample_id, args.output_root))
    else:
        parser.error("Specify --sample-id")


if __name__ == "__main__":
    main()
