"""Explicit network-enabled asset preparation. Run with no media or transcript mounts."""

from __future__ import annotations

import argparse
from pathlib import Path

from .artifacts import sha256_file, write_json

REPOSITORIES = {
    "nllb": "facebook/nllb-200-distilled-600M",
    "translategemma": "google/translategemma-4b-it",
    "eurollm": "utter-project/EuroLLM-9B-Instruct",
    "parakeet": "nvidia/parakeet-tdt-0.6b-v3",
    "qwen-asr": "Qwen/Qwen3-ASR-1.7B",
    "omni": "Qwen/Qwen2.5-Omni-7B",
    "whisper": "Systran/faster-whisper-large-v3",
}


def prepare(backend: str, destination: Path, revision: str) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a new model destination; existing caches are never modified")
    repository = REPOSITORIES[backend]
    resolved = HfApi().model_info(repository, revision=revision).sha
    if not resolved:
        raise ValueError("Cannot resolve immutable checkpoint revision")
    patterns = ["*.nemo", "README.md", "LICENSE*"] if backend == "parakeet" else None
    snapshot_download(
        repository,
        revision=resolved,
        local_dir=destination,
        allow_patterns=patterns,
        ignore_patterns=["*.bin", "*.pt", "*.pth"]
        if (backend != "whisper" and backend != "parakeet")
        else None,
    )
    files = {
        str(path.relative_to(destination)): {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(destination.rglob("*"))
        if path.is_file() and ".cache" not in path.parts
    }
    identity = {
        "schema_version": 1,
        "kind": "model_assets",
        "backend": backend,
        "repository": repository,
        "revision": resolved,
        "requested_revision": revision,
        "files": files,
    }
    write_json(destination / "benchmark-model.json", identity)
    return identity


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=REPOSITORIES)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument(
        "--revision", required=True, help="Upstream revision, resolved and recorded as a commit"
    )
    args = parser.parse_args(argv)
    identity = prepare(args.backend, args.destination, args.revision)
    print(f"Prepared {identity['repository']} at {identity['revision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
