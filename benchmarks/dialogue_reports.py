"""Immutable CPU-only exports of experimental dialogue reconstruction."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import sha256_file, utc_now, write_json


def reconstruct_source(
    source: Path, output_root: Path, strategy: str = "sentences", *,
    max_chars: int | None = None, max_seconds: float = 45.0, gap_seconds: float = 1.5,
    context_units: int = 1, min_chars: int = 250, target_chars: int = 350,
) -> Path:
    from .dialogue import load_dialogue, reconstruct_dialogue

    source, output_root = source.resolve(), output_root.resolve()
    if output_root.is_relative_to(source.parent):
        raise ValueError("Use separate application storage outside source artifact directories")
    source_sha = sha256_file(source)
    result = reconstruct_dialogue(
        load_dialogue(source), strategy, max_chars=max_chars, max_seconds=max_seconds,
        gap_seconds=gap_seconds, context_units=context_units,
        min_chars=min_chars, target_chars=target_chars,
    )
    if sha256_file(source) != source_sha:
        raise ValueError("Source changed during dialogue reconstruction")
    output = output_root / "dialogue" / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "dialogue.json", result)
    write_json(output / "manifest.json", {
        "schema_version": 1, "kind": "dialogue_reconstruction_export", "status": "complete",
        "created_at": utc_now(), "source": {"path": str(source), "sha256": source_sha},
        "artifact": {"path": "dialogue.json", "sha256": sha256_file(output / "dialogue.json")},
        "implementation_sha256": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in ("dialogue.py", "dialogue_reports.py")
        },
        "inference_performed": False, "subtitle_cues_produced": False,
    })
    return output
