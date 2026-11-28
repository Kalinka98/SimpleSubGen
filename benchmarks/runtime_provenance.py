"""Worker-side provenance for the V1 implementation actually imported at runtime."""

from __future__ import annotations

import sys
from pathlib import Path

from .artifacts import sha256_file

V1_MODULES = (
    "config.defaults",
    "config.loader",
    "config.models",
    "transcription.model",
    "transcription.transcriber",
    "core.languages",
    "core.models",
    "core.logger",
)


def v1_runtime_provenance(backend, *, modules=None) -> dict:
    """Inspect loaded modules and the loaded wrapper without importing V1 or ML libraries."""
    modules = sys.modules if modules is None else modules
    records = {}
    for name in V1_MODULES:
        module = modules.get(name)
        filename = getattr(module, "__file__", None)
        record = {"path": None, "sha256": None, "unavailable_reason": None}
        if module is None:
            record["unavailable_reason"] = "Module was not imported in this worker"
        elif not filename:
            record["unavailable_reason"] = "Imported module does not expose __file__"
        else:
            try:
                path = Path(filename).resolve(strict=True)
                record.update(path=str(path), sha256=sha256_file(path))
            except (OSError, TypeError, ValueError) as exc:
                record["unavailable_reason"] = f"{type(exc).__name__}: {exc}"
        records[name] = record

    configuration = None
    configuration_reason = None
    try:
        config = backend._whisper_context._model.config
        # Read the wrapper's effective fields, rather than copying the requested
        # settings or the baseline helper's fixed descriptions of V1 algorithm settings.
        configuration = {
            "whisper_model": config.whisper.model,
            "device": config.whisper.device,
            "target_languages": [lang.iso639_1 for lang in config.languages.targets],
            "preferred_audio_languages": [
                lang.iso639_1 for lang in config.languages.preferred_audio_languages
            ],
        }
    except (AttributeError, TypeError, ValueError) as exc:
        configuration_reason = (
            f"Loaded V1 wrapper configuration unavailable: {type(exc).__name__}: {exc}"
        )

    return {
        "evidence_scope": "Actual imported runtime module files and loaded V1 wrapper configuration",
        "modules": records,
        "effective_configuration": configuration,
        "effective_configuration_unavailable_reason": configuration_reason,
        "note": (
            "Module hashes are measured inside this worker using imported modules' __file__ paths. "
            "They identify the container implementation separately from host plan source hashes and "
            "the mounted benchmark adapter hashes; equality with host application sources is not assumed."
        ),
    }
