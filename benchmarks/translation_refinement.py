"""Prepare a separate source-only translation matrix; never execute inference."""

from __future__ import annotations

import copy
import shutil
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text
from .dialogue import BOUNDED_VERSION, load_dialogue, reconstruct_dialogue
from .frozen_translation import read_frozen_units
from .prepared_translation_evaluation import _english_lineage
from .translation_execution import _plan, _prepared_job
from .translation_preparation import PARAMETERS, SCENES, _UNIT_KEYS, _command, _shell_command

VERSION = "translation-quality-refinement-v1"
CONDITIONS = (
    ("nllb-segments-v1-like", "nllb", "segments"),
    ("nllb-bounded", "nllb", "bounded"),
    ("translategemma-bounded", "translategemma", "bounded"),
    ("eurollm-bounded", "eurollm", "bounded"),
)


def _copy_exact(source: Path, target: Path, digest: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    shutil.copyfile(source, temporary)
    if sha256_file(temporary) != digest:
        raise ValueError("Frozen English input changed during copying")
    temporary.replace(target)


def prepare_refinement(
    plan_path: Path, output_root: Path, *, min_chars: int = 250,
    target_chars: int = 350, max_chars: int = 500,
) -> Path:
    """Reuse exact English/model identities, export one shared bounded file per scene."""
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (min_chars, target_chars, max_chars)) or not 1 <= min_chars <= target_chars <= max_chars:
        raise ValueError("Bounded grouping requires integer minimum <= target <= maximum")
    plan_path = plan_path.resolve(strict=True)
    parent, parent_identity = _plan(plan_path)
    if parent.get("preparation_version") or {s["sample_id"] for s in parent["scenes"]} != set(SCENES):
        raise ValueError("Use the original five-scene translation preparation as the parent")
    if len(parent["jobs"]) != 30:
        raise ValueError("Expected the original thirty-job preparation")
    output_root = output_root.resolve()
    protected = [plan_path.parent, Path(parent["inventory"]["path"]).parent]
    protected.extend(Path(s["english_source"]["path"]).parent for s in parent["scenes"])
    if any(output_root.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Use separate storage outside historical preparation and references")
    # These routines open English files/registration metadata only, never Bulgarian.
    for job in parent["jobs"]:
        _prepared_job(parent, job)
    for scene in parent["scenes"]:
        _english_lineage(parent, {"sample_id": scene["sample_id"]}, read_json(scene["transcript"]["path"]))
    models = copy.deepcopy(parent["models"])
    for model in models.values():
        stats = {}
        for name, identity in model["historical_model_identity"]["files"].items():
            path = (Path(model["model_path"]) / name).resolve(strict=True)
            if not path.is_relative_to(Path(model["model_path"]).resolve()) or path.stat().st_size != identity["size_bytes"]:
                raise ValueError("Existing model cache availability/size differs from the immutable identity")
            stats[name] = {"size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        model["current_asset_stats"] = stats
    identifier = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    destination = output_root / f"translation-refinement-{identifier}"
    destination.mkdir(parents=True, exist_ok=False)
    bounded_parameters = {**PARAMETERS, "max_chars": max_chars, "min_chars": min_chars,
                          "target_chars": target_chars, "context_units": 0}
    scenes, jobs = [], []
    for original in parent["scenes"]:
        sample_id = original["sample_id"]
        directory = destination / "inference-inputs" / sample_id
        transcript_path = directory / "transcript.json"
        _copy_exact(Path(original["transcript"]["path"]), transcript_path, original["transcript"]["sha256"])
        transcript_identity = file_identity(transcript_path)
        segments_path = directory / "units.segments.json"
        _copy_exact(Path(original["frozen_units"]["segments"]["path"]), segments_path,
                    original["frozen_units"]["segments"]["sha256"])
        source = load_dialogue(Path(original["english_source"]["path"]))
        reconstruction = reconstruct_dialogue(source, "bounded", **bounded_parameters)
        if reconstruction["canonical_text"] != read_json(transcript_path)["canonical_text"]:
            raise ValueError("Bounded reconstruction changed frozen English text")
        frozen = {
            "schema_version": 1, "kind": "frozen_translation_units", "language": "en",
            "strategy": "bounded", "transcript_sha256": transcript_identity["sha256"],
            "source_sha256": original["english_source"]["sha256"],
            "configuration": bounded_parameters, "reconstruction_version": BOUNDED_VERSION,
            "canonical_text": reconstruction["canonical_text"],
            "units": [{key: copy.deepcopy(value) for key, value in unit.items() if key in _UNIT_KEYS}
                      for unit in reconstruction["translation_units"]],
        }
        bounded_path = directory / "units.bounded.json"
        write_json(bounded_path, frozen)
        artifacts = {"segments": file_identity(segments_path), "bounded": file_identity(bounded_path)}
        counts = {key: len(read_json(identity["path"])["units"]) for key, identity in artifacts.items()}
        scenes.append({**copy.deepcopy(original), "transcript": transcript_identity,
                       "frozen_units": artifacts, "unit_counts": counts,
                       "grouping_diagnostics": {
                           "bounded_characters": [len(u["text"]) for u in frozen["units"]],
                           "oversized_unit_ids": [u["unit_id"] for u in frozen["units"] if u["oversize"]],
                           "exact_character_coverage": True,
                       }})
        for condition, backend, strategy in CONDITIONS:
            parameters = bounded_parameters if strategy == "bounded" else PARAMETERS
            output_path = destination / "execution-output" / condition / sample_id
            output_path.mkdir(parents=True, exist_ok=False)
            job = {"job_id": f"{sample_id}--{condition}", "sample_id": sample_id,
                   "condition": condition, "backend": backend, "strategy": strategy,
                   "status": "proposed_not_executed", "transcript": transcript_identity,
                   "frozen_units": artifacts[strategy], "parameters": copy.deepcopy(parameters),
                   "target_language": "bg", "route": "direct", "context_output": None,
                   "output_root": str(output_path)}
            job["future_command_argv"] = _command(job, models[backend], output_path)
            job["future_command_shell"] = _shell_command(job["future_command_argv"])
            read_frozen_units(Path(artifacts[strategy]["path"]), transcript_path, {
                "frozen_units_sha256": artifacts[strategy]["sha256"], "strategy": strategy,
                "route": "direct", "max_chars": parameters["max_chars"],
                "block_seconds": parameters["max_seconds"], "gap_seconds": parameters["gap_seconds"],
                "context_units": parameters["context_units"],
                **({key: parameters[key] for key in ("min_chars", "target_chars")} if strategy == "bounded" else {}),
            })
            jobs.append(job)
    report = {
        **{key: copy.deepcopy(parent[key]) for key in ("inventory", "selection", "registration", "guards")},
        "schema_version": 1, "kind": "translation_benchmark_preparation",
        "preparation_version": VERSION, "created_at": utc_now(), "status": "prepared_no_inference",
        "parent_preparation": parent_identity, "scenes": scenes, "models": models, "jobs": jobs,
        "design": {"scene_count": 5, "condition_count": 4, "job_count": 20,
                   "conditions": [{"condition": c, "backend": b, "strategy": s} for c, b, s in CONDITIONS],
                   "bounded_parameters": bounded_parameters,
                   "shared_units": "One bounded English unit file per scene; all three models use the identical path and SHA256",
                   "context_policy": "All bounded text is owned current dialogue; no previous/current/following prompt or unowned neighbor input",
                   "terminology": "No enforcement, reference-derived glossary or scene-specific prompt corrections; future separate condition only"},
        "control_limits": [
            "NLLB original-segment control uses frozen reviewed English cue segments, rather than V1 Whisper-generated segments.",
            "Canonical ownership includes explicit join-separator whitespace; exact original independent segment content/order is retained.",
            "NLLB benchmark disables input truncation and rejects more than 512 input tokens; V1 tokenizer requests truncation=True.",
            "Both request max_length=512 and forced target BOS. Benchmark explicitly sets do_sample=False/repetition_penalty=1.0; V1 relies on loaded generation defaults for these settings.",
            "Existing cached generation configuration and runtime/image/model fingerprints remain separate evidence; this is V1-like, not proven exact baked V1 runtime parity.",
        ],
        "limitations": [
            "No inference, translations, semantic improvements, model winners or target subtitle timings are produced.",
            "Character bounds do not establish native token feasibility; retain indivisible overlength sentences and fail native token checks without truncation.",
            "Pinned image identities are reused; Docker/CUDA availability is not checked during CPU preparation. Cache file sizes are current; weight hashes remain pinned historical evidence until inference fingerprints them.",
            "Source ambiguities and clipped English remain unchanged. Grouping does not verify the transcript or infer speakers/acoustic pauses.",
        ],
        "implementation": {name: sha256_file(Path(__file__).with_name(name)) for name in (
            "translation_refinement.py", "dialogue.py", "frozen_translation.py", "translation_preparation.py",
            "experiment_cli.py", "translation_backends.py", "translation_execution.py")},
    }
    write_json(destination / "report.json", report)
    write_text(destination / "future-commands.txt", "\n\n".join(job["future_command_shell"] for job in jobs) + "\n")
    write_json(destination / "manifest.json", {
        "schema_version": 1, "kind": "translation_preparation_manifest",
        "files": {str(p.relative_to(destination)): sha256_file(p) for p in sorted(destination.rglob("*")) if p.is_file()},
        "parent_preparation": parent_identity,
    })
    return destination
