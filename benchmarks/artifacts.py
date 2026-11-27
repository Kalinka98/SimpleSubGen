"""Small, versioned file contracts for experiments, independent of production state."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

SCHEMA_VERSION = 1


class SegmentRecord(TypedDict):
    start: float
    end: float
    text: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: str | Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON number: {value}")

    with Path(path).open(encoding="utf-8") as handle:
        value = json.load(handle, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version={SCHEMA_VERSION}")
    return value


def write_json(path: str | Path, value: dict[str, Any]) -> None:
    """Finalize metadata atomically; incomplete JSON never appears as a completed file."""
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    write_text(path, payload)


def write_text(path: str | Path, payload: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve(strict=True)
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Input changed while its fingerprint was being computed")
    return {
        "path": str(path),
        "sha256": digest,
        "size_bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns,
    }


def validate_segments(value: object) -> list[SegmentRecord]:
    if not isinstance(value, list):
        raise ValueError("segments must be a list")
    records = []
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError("Each segment needs start, end and text")
        start, end = item.get("start"), item.get("end")
        if any(isinstance(t, bool) or not isinstance(t, (float, int)) for t in (start, end)):
            raise ValueError("Segment times must be numeric")
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("Segment times must be finite")
        # Retain V1 timing defects for evaluation rather than silently repairing them.
        records.append({"start": float(start), "end": float(end), "text": item["text"]})
    return records


def read_transcript(path: str | Path) -> dict[str, Any]:
    value = read_json(path)
    if value.get("kind") != "transcript":
        raise ValueError("Translation requires a transcript artifact, not an evaluation reference")
    from core.languages import get_language

    get_language(value.get("language", ""))
    value["segments"] = validate_segments(value.get("segments"))
    if value.get("input_provenance") not in {"asr_v1", "manually_corrected"}:
        raise ValueError("Set input_provenance to asr_v1 or manually_corrected")
    return value


def artifact_path(run_dir: Path, relative: str) -> Path:
    if Path(relative).is_absolute():
        raise ValueError("Artifact paths must be relative to the run directory")
    path = (run_dir / relative).resolve()
    if not path.is_relative_to(run_dir.resolve()):
        raise ValueError("Artifact path escapes the run directory")
    return path


def create_run(output_root: Path, source: Path, mode: str) -> tuple[Path, dict[str, Any]]:
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError("Input must be a file")
    output_root = output_root.resolve()
    if mode not in {"translate", "experiment-translate"} and output_root.is_relative_to(source.parent):
        raise ValueError("Choose application storage outside the input's media directory")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    run_dir = output_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "run",
        "run_id": run_id,
        "mode": mode,
        "status": "pending",
        "created_at": utc_now(),
        "input": {"path": str(source)},
        "configuration": {},
        "models": {},
        "timings_seconds": {},
        "resources": {},
        "artifacts": {"translations": {}, "subtitles": {}},
        "error": None,
    }
    write_json(run_dir / "manifest.json", manifest)
    return run_dir, manifest


def select_sample(manifest_path: Path, sample_id: str) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    if set(manifest) - {"schema_version", "samples"}:
        raise ValueError("Inference manifests accept only schema_version and samples")
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        raise ValueError("Manifest samples must be a list")
    allowed = {
        "id", "media_path", "start_seconds", "duration_seconds", "source_language", "edition", "tags"
    }
    identifiers = set()
    for sample in samples:
        if not isinstance(sample, dict) or set(sample) - allowed:
            raise ValueError("Unknown sample fields; keep references outside inference manifests")
        identifier = sample.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Sample IDs must be unique nonempty strings")
        identifiers.add(identifier)
    matches = [s for s in samples if s["id"] == sample_id]
    if not matches:
        raise ValueError(f"Unknown sample: {sample_id}")
    sample = matches[0]
    source = Path(sample["media_path"])
    if not source.is_absolute():
        source = manifest_path.resolve().parent / source
    # Annotations (including source_language) are deliberately not passed to inference.
    return {
        "file": str(source),
        "start": sample.get("start_seconds", 0.0),
        "duration": sample.get("duration_seconds"),
        "sample_id": sample_id,
    }
