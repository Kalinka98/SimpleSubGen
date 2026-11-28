"""Explicit network-enabled asset preparation. Run with no media or transcript mounts."""

from __future__ import annotations

import argparse
import re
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

MODEL_VARIANTS = {
    "omni": {
        "7b": "Qwen/Qwen2.5-Omni-7B",
        "3b": "Qwen/Qwen2.5-Omni-3B",
    },
}

# Auxiliary Torch files may be required even when inference weights use safetensors.
REQUIRED_ASSETS = {"omni": ("spk_dict.pt",)}


def model_specification(backend: str, variant: str | None = None) -> dict:
    if backend not in REPOSITORIES:
        raise ValueError(f"Unknown model backend: {backend}")
    if backend in MODEL_VARIANTS:
        selected = variant or "7b"
        if selected not in MODEL_VARIANTS[backend]:
            raise ValueError(f"Unsupported {backend} variant: {selected}")
        repository = MODEL_VARIANTS[backend][selected]
    else:
        if variant not in (None, "default"):
            raise ValueError(f"Unsupported {backend} variant: {variant}")
        selected, repository = "default", REPOSITORIES[backend]
    return {
        "backend": backend,
        "variant": selected,
        "repository": repository,
        "required_assets": list(REQUIRED_ASSETS.get(backend, ())),
    }


def prepare(backend: str, destination: Path, revision: str, variant: str | None = None) -> dict:
    from huggingface_hub import HfApi, snapshot_download

    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose a new model destination; existing caches are never modified")
    specification = model_specification(backend, variant)
    repository = specification["repository"]
    resolved = HfApi().model_info(repository, revision=revision).sha
    if not isinstance(resolved, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", resolved):
        raise ValueError("Cannot resolve immutable checkpoint revision")
    patterns = ["*.nemo", "README.md", "LICENSE*"] if backend == "parakeet" else None
    ignore = ["*.bin", "*.pt", "*.pth"] if backend not in {"whisper", "parakeet"} else None
    snapshot_download(
        repository,
        revision=resolved,
        local_dir=destination,
        allow_patterns=patterns,
        ignore_patterns=ignore,
    )
    if specification["required_assets"]:
        from huggingface_hub import hf_hub_download

        for name in specification["required_assets"]:
            # Explicit fetch bypasses the broad weight exclusion for this named asset only.
            hf_hub_download(repository, filename=name, revision=resolved, local_dir=destination)
            if not (destination / name).is_file():
                raise FileNotFoundError(f"Required model asset was not prepared: {name}")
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
        "variant": specification["variant"],
        "repository": repository,
        "revision": resolved,
        "requested_revision": revision,
        "files": files,
        "required_assets": specification["required_assets"],
        "download_policy": {
            "allow_patterns": patterns,
            "ignore_patterns": ignore,
            "required_assets_fetched_explicitly": specification["required_assets"],
        },
    }
    write_json(destination / "benchmark-model.json", identity)
    return identity


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=REPOSITORIES)
    parser.add_argument(
        "--variant", help="Explicit checkpoint variant; Omni accepts 3b or 7b (default 7b)"
    )
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument(
        "--revision", required=True, help="Upstream revision, resolved and recorded as a commit"
    )
    args = parser.parse_args(argv)
    identity = prepare(args.backend, args.destination, args.revision, args.variant)
    print(f"Prepared {identity['repository']} at {identity['revision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
