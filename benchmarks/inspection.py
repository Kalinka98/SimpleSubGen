"""Read-only diagnostics and inventory; inference libraries are never imported here."""

from __future__ import annotations

import csv
import importlib.metadata
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".mov"}
SUBTITLE_EXTENSIONS = {".srt", ".vtt", ".ass", ".ssa", ".sub", ".idx"}
PACKAGES = (
    "torch", "torchaudio", "transformers", "faster-whisper", "stable-ts-whisperless",
    "huggingface-hub", "sentencepiece", "ctranslate2", "pydantic", "rich", "python-dotenv",
)


def command(args: list[str], timeout: int = 20) -> dict:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return {
            "returncode": result.returncode,
            "stdout": result.stdout,
            "error": None if result.returncode == 0 else (
                result.stderr.strip()[-2000:] or result.stdout.strip()[-2000:]
                or f"Command exited with {result.returncode}"
            ),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": None, "stdout": "", "error": str(exc)}


def number(value: object) -> float | None:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) and parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _model_cache(path: Path) -> dict:
    path = path.expanduser().absolute()
    result = {"path": str(path), "exists": path.is_dir(), "models": [], "error": None}
    if not path.is_dir():
        result["error"] = "Model/cache directory unavailable"
        return result
    try:
        models = sorted(p for p in path.iterdir() if p.is_dir() and p.name.startswith("models--"))
        for model in (models or [path])[:100]:
            snapshots = model / "snapshots"
            entries = sorted(p for p in snapshots.iterdir() if p.is_dir()) if (
                snapshots.is_dir()
            ) else [model]
            for snapshot in entries[:20]:
                names = [p.name for p in snapshot.iterdir() if p.is_file()]
                result["models"].append({
                    "name": model.name,
                    "revision": snapshot.name if snapshots.is_dir() else None,
                    "weight_files_present": any(
                        n.endswith((".safetensors", ".bin", ".pt")) for n in names
                    ),
                    "tokenizer_files_present": any("tokenizer" in n for n in names),
                })
        result["note"] = "Presence only; completeness and offline loading are not verified"
    except OSError as exc:
        result["error"] = str(exc)
    return result


def doctor(gpu_smoke: bool = False, model_paths: list[Path] | None = None) -> dict:
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    binaries = {}
    for name in ("ffmpeg", "ffprobe"):
        executable = shutil.which(name)
        check = command([executable, "-version"]) if executable else {
            "stdout": "", "error": f"{name} not found on PATH"
        }
        binaries[name] = {
            "path": executable,
            "version": next(iter(check["stdout"].splitlines()), None),
            "error": check["error"],
        }
    gpu = command([
        "nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ])
    rows = list(csv.reader(io.StringIO(gpu["stdout"]))) if gpu["error"] is None else []
    gpu = {
        "gpus": [
            dict(zip(("index", "name", "driver_version", "total_mib", "used_mib"),
                     [cell.strip() for cell in row])) for row in rows if len(row) == 5
        ] or None,
        "error": gpu["error"] or (None if rows else "No GPU rows returned"),
    }
    smoke = {"requested": gpu_smoke, "result": None, "error": None}
    if gpu_smoke:
        script = (
            "import json, torch\n"
            "r={'torch':str(torch.__version__),'cuda':torch.version.cuda,"
            "'cudnn':torch.backends.cudnn.version(),"
            "'cuda_available':torch.cuda.is_available(),'success':False}\n"
            "if r['cuda_available']:\n"
            " t=torch.ones(2,device='cuda'); torch.cuda.synchronize()\n"
            " r['success']=t.sum().item()==2\n"
            "print(json.dumps(r))\n"
        )
        check = command([sys.executable, "-c", script], timeout=60)
        smoke["error"] = check["error"]
        if check["error"] is None:
            try:
                smoke["result"] = json.loads(check["stdout"].splitlines()[-1])
                if not smoke["result"]["success"]:
                    smoke["error"] = "Torch CUDA execution unavailable"
            except (ValueError, IndexError, KeyError) as exc:
                smoke["error"] = f"Invalid GPU smoke-test response: {exc}"
    root = Path(__file__).resolve().parents[1]
    project = {}
    try:
        metadata = tomllib.loads((root / "pyproject.toml").read_text())["project"]
        lock = tomllib.loads((root / "uv.lock").read_text())
        locked = next(p for p in lock["package"] if p["name"] == metadata["name"])
        project = {
            "project_version": metadata["version"], "locked_version": locked["version"],
            "version_consistent": metadata["version"] == locked["version"],
        }
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        project["error"] = str(exc)
    if model_paths is None:
        default = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
        home = Path(os.environ.get("HF_HOME", default / "huggingface"))
        model_paths = [Path(os.environ.get("HF_HUB_CACHE", home / "hub"))]
    return {
        "schema_version": 1, "kind": "doctor",
        "python": {"version": platform.python_version(), "executable": sys.executable,
                   "matches_python_3_12": sys.version_info[:2] == (3, 12)},
        "packages": packages, "project": project, "binaries": binaries,
        "gpu": gpu, "gpu_smoke": smoke,
        "model_caches": [_model_cache(Path(p)) for p in model_paths],
        "offline_environment": {key: os.environ.get(key) for key in (
            "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"
        )},
    }


def probe_media(path: Path) -> dict:
    path = path.expanduser().resolve()
    result = {"path": str(path), "status": "failed", "duration_seconds": None,
              "streams": [], "format": {}, "error": None}
    try:
        stat = path.stat()
        result.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    except OSError as exc:
        result["error"] = str(exc)
        return result
    query = command(["ffprobe", "-v", "error", "-show_format", "-show_streams",
                     "-of", "json", str(path)])
    if query["error"]:
        result["error"] = query["error"]
        return result
    try:
        data = json.loads(query["stdout"])
        result["format"] = data.get("format", {})
        result["streams"] = data.get("streams", [])
        duration = number(result["format"].get("duration"))
        if duration is None:
            values = [number(s.get("duration")) for s in result["streams"]]
            duration = max((v for v in values if v is not None), default=None)
        result.update(status="complete", duration_seconds=duration)
    except (ValueError, TypeError, AttributeError) as exc:
        result["error"] = f"Invalid ffprobe output: {exc}"
    return result


def inventory(roots: list[Path]) -> dict:
    anchors, errors, skipped, candidates = [], [], [], set()
    for supplied in roots:
        try:
            root = supplied.expanduser().resolve(strict=True)
            if not root.is_dir() and not root.is_file():
                raise ValueError("Not a regular file or directory")
            anchors.append(root)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({"path": str(supplied), "error": str(exc)})
    directories = [r for r in anchors if r.is_dir()]

    def add(path: Path) -> None:
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            return
        try:
            resolved = path.resolve(strict=True)
            if not (resolved in anchors or any(resolved.is_relative_to(r) for r in directories)):
                skipped.append({"path": str(path), "reason": "Symlink outside explicit roots"})
            elif resolved.is_file():
                candidates.add(resolved)
        except (OSError, RuntimeError) as exc:
            errors.append({"path": str(path), "error": str(exc)})

    for root in anchors:
        if root.is_file():
            add(root)
        else:
            for current, dirs, names in os.walk(
                root, followlinks=False,
                onerror=lambda exc: errors.append({"path": exc.filename, "error": str(exc)}),
            ):
                skipped.extend(
                    {"path": str(Path(current) / d), "reason": "Directory symlink not traversed"}
                    for d in dirs if (Path(current) / d).is_symlink()
                )
                dirs[:] = sorted(d for d in dirs if not (Path(current) / d).is_symlink())
                for name in sorted(names):
                    add(Path(current) / name)
    files = []
    for path in sorted(candidates):
        entry = probe_media(path)
        try:
            entry["external_subtitles"] = [
                {"filename": p.name, "extension": p.suffix.lower()}
                for p in sorted(path.parent.iterdir())
                if p.is_file() and p.suffix.lower() in SUBTITLE_EXTENSIONS
                and (p.stem == path.stem or p.name.startswith(path.stem + "."))
            ]
        except OSError as exc:
            entry["external_subtitles"] = None
            entry["subtitle_inspection_error"] = str(exc)
        files.append(entry)
    known = [f["duration_seconds"] for f in files if f["duration_seconds"] is not None]
    unknown = len(files) - len(known)
    return {
        "schema_version": 1, "kind": "inventory", "roots": [str(r) for r in anchors],
        "files": files, "errors": errors, "skipped": skipped,
        "summary": {
            "media_files": len(files),
            "probe_failures": sum(f["status"] != "complete" for f in files),
            "unknown_duration_files": unknown,
            "known_duration_seconds": sum(known) if known else (
                None if files or errors else 0.0
            ),
            "excluded_paths": len(skipped),
            "total_duration_seconds": None if unknown or errors or skipped else sum(known),
        },
    }
