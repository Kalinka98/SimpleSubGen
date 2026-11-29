"""Phase 1 single-model experiments; no production scheduling or subtitle publication."""

from __future__ import annotations

import importlib.metadata
import shutil
import sys
import time
from pathlib import Path

from .artifacts import file_identity, read_json, sha256_file, utc_now, validate_segments, write_json
from .baseline import _measure, _scratch, extract_clip
from .inspection import probe_media
from .screening import screen_output
from .translation_backends import TranslationBackend, parse_context_output
from .units import build_units, validate_strategy


def model_identity(path: Path, backend: str) -> dict:
    if not path.exists():
        raise ValueError("Prepare a local model path before offline inference")
    provenance = (
        path / "benchmark-model.json" if path.is_dir() else path.with_suffix(".identity.json")
    )
    prepared = read_json(provenance) if provenance.is_file() else None
    files = (
        sorted(
            p
            for p in path.rglob("*")
            if p.is_file() and ".cache" not in p.parts and p.name != "benchmark-model.json"
        )
        if path.is_dir()
        else [path]
    )
    if not files:
        raise ValueError("Local model directory is empty")
    identities = {
        str(p.relative_to(path)) if path.is_dir() else p.name: {
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }
        for p in files
    }
    if prepared and prepared.get("files") != identities:
        raise ValueError("Model files differ from the prepared immutable asset record")
    return {
        "backend": backend,
        "local_path": str(path.resolve()),
        "files": identities,
        "repository": prepared.get("repository") if prepared else None,
        "revision": prepared.get("revision") if prepared else None,
        "provenance": prepared
        or {"note": "No immutable upstream revision recorded; file hashes retained"},
        "precision": None,
        "precision_reason": "Model has not been loaded; requested precision is not observed evidence",
        "requested_precision": (
            "NF4 double quantization"
            if backend in {"eurollm", "omni"}
            else "native checkpoint/default; see observed settings"
            if backend == "parakeet"
            else "bfloat16"
            if backend == "translategemma"
            else "float16"
        ),
    }


def _record_loaded_model(manifest: dict, backend, name: str) -> None:
    observed = getattr(backend, "observed_settings", None)
    identity = manifest["models"][name]
    identity["observed_settings"] = observed
    identity["precision"] = (observed or {}).get("model_dtype")
    identity["precision_reason"] = (
        None if identity["precision"] is not None
        else "Backend does not expose an observed model dtype; see requested settings separately"
    )


def _read_source(path: Path, *, candidate: bool = False) -> dict:
    value = read_json(path)
    if value.get("kind") != "transcript":
        raise ValueError("Expected a transcript artifact, never an evaluation reference")
    allowed = (
        {"asr_v1", "asr_experimental"}
        if candidate
        else {
            "asr_v1",
            "asr_experimental",
            "manually_corrected",
        }
    )
    if value.get("input_provenance") not in allowed:
        raise ValueError("Invalid source provenance for this experiment")
    from core.languages import get_language

    get_language(value.get("language", ""))
    value["segments"] = validate_segments(value.get("segments"))
    if not value["segments"] and not isinstance(value.get("text"), str):
        raise ValueError("Transcript needs source segments or raw text")
    return value


def _translate(source: Path, spec: dict, manifest: dict, directory: Path, factory) -> None:
    transcript = _read_source(source)
    source_segments = transcript["segments"]
    frozen_path = Path(spec["frozen_units"]) if spec.get("frozen_units") else None
    if not source_segments and frozen_path is None:
        # These are decoded chunk coverage intervals, not acoustic segment timestamps.
        chunks = (transcript.get("raw") or {}).get("chunks", [])
        if not chunks:
            raise ValueError(
                "Raw source text needs explicitly recorded chunk coverage for grouping"
            )
        source_segments = [
            {
                "start": chunk["offset_seconds"],
                "end": chunk["offset_seconds"] + chunk["duration_seconds"],
                "text": chunk["result"]["text"],
            }
            for chunk in chunks
        ]
        manifest["source_unit_note"] = "Raw ASR chunk coverage only; no acoustic timing inferred"
    validate_strategy(spec["backend"], spec["strategy"])
    if spec.get("context_output", "json") not in {"plain", "json"}:
        raise ValueError("Unknown context output contract")
    if spec.get("context_output") == "plain" and (spec["backend"] != "eurollm" or spec["strategy"] != "context"):
        raise ValueError("Plain context output requires the EuroLLM context strategy")
    if frozen_path is not None:
        from .frozen_translation import read_frozen_units

        units = read_frozen_units(frozen_path, source, spec)
        shutil.copyfile(frozen_path, directory / "units.json")
        if sha256_file(directory / "units.json") != spec["frozen_units_sha256"]:
            raise ValueError("Frozen translation units changed during input copying")
        manifest["frozen_translation_units"] = {
            "path": str(frozen_path), "sha256": spec["frozen_units_sha256"],
            "copied_artifact": "units.json", "regrouped": False,
            "identity_owner": "Python; model output supplies translation text only when context_output=plain",
        }
    else:
        units = build_units(
            source_segments,
            spec["strategy"],
            max_chars=spec["max_chars"],
            max_seconds=spec["block_seconds"],
            gap_seconds=spec["gap_seconds"],
            context_units=spec["context_units"],
        )
        write_json(
            directory / "units.json",
            {
                "schema_version": 1,
                "kind": "translation_units",
                "source_transcript_sha256": manifest["input"]["sha256"],
                "units": units,
            },
        )
    shutil.copyfile(source, directory / "source-transcript.json")
    manifest["artifacts"].update(translation_input="source-transcript.json", units="units.json")
    source_language = transcript["language"]
    backend = factory(spec["backend"], Path(spec["model_path"]), spec)
    try:
        with _measure(manifest, directory, "model_load"):
            backend.load()
            _record_loaded_model(manifest, backend, spec["backend"])
        targets = spec["targets"]
        outputs = {}
        # One model remains loaded. The English pivot is frozen before any Bulgarian generation.
        ordered = (
            ["en"] + [t for t in targets if t != "en"] if spec["route"] == "via-en" else targets
        )
        for target in ordered:
            document = {
                "schema_version": 1,
                "kind": "translation",
                "language": target,
                "source_language": source_language,
                "input_provenance": transcript["input_provenance"],
                "source_transcript_sha256": manifest["input"]["sha256"],
                "method": spec["backend"],
                "strategy": spec["strategy"],
                "route": spec["route"],
                "timing_note": "Unit times describe source spans only; no target alignment or SRT produced",
                "units": [],
            }
            relative = f"translation.{target}.json"
            manifest["artifacts"]["translations"][target] = relative
            with _measure(manifest, directory, f"translation_{target}"):
                for index, unit in enumerate(units):
                    row = {
                        "unit_id": unit["unit_id"],
                        "source_ids": unit["source_ids"],
                        "start": unit["start"],
                        "end": unit["end"],
                        "source_text": unit["text"],
                        "text": None,
                        "raw_output": None,
                        "generation": None,
                        "error": None,
                    }
                    if frozen_path is not None:
                        row["source_ownership"] = {
                            key: unit[key] for key in (
                                "owned_char_span", "source_spans", "recognition_unit_ids", "timing",
                            ) if key in unit
                        }
                    actual = dict(unit)
                    language = source_language
                    try:
                        if spec["route"] == "via-en" and target != "en":
                            pivot = outputs["en"]["units"][index]
                            if pivot["error"]:
                                raise ValueError(
                                    "English pivot failed; no Bulgarian generation attempted"
                                )
                            actual["text"] = pivot["text"]
                            language = "en"
                            row["pivot_text"] = pivot["text"]
                            if spec["strategy"] == "context":
                                # Context must be in the pivot language too. Never mix original Italian
                                # with a prompt declaring all context to be English.
                                neighbors = outputs["en"]["units"]
                                context_ids = actual.get("context_source_ids", {})
                                before = [
                                    n
                                    for n in neighbors[:index]
                                    if set(n["source_ids"]).issubset(
                                        context_ids.get("previous", [])
                                    )
                                ]
                                after = [
                                    n
                                    for n in neighbors[index + 1 :]
                                    if set(n["source_ids"]).issubset(context_ids.get("next", []))
                                ]
                                window = before + after
                                if any(neighbor["error"] for neighbor in window):
                                    raise ValueError(
                                        "English context pivot contains a failed neighbor"
                                    )
                                actual["previous_text"] = " ".join(n["text"] for n in before)
                                actual["next_text"] = " ".join(n["text"] for n in after)
                                if (
                                    sum(
                                        len(actual[k])
                                        for k in ("text", "previous_text", "next_text")
                                    )
                                    > spec["max_chars"]
                                ):
                                    raise ValueError(
                                        "English pivot context exceeds frozen character budget; regroup explicitly"
                                    )
                        if language == target:
                            row.update(
                                text=actual["text"],
                                raw_output=actual["text"],
                                method="source_reuse",
                            )
                        else:
                            result = backend.translate(actual, language, target)
                            row.update(result)
                            row["text"] = (
                                parse_context_output(row["raw_output"], actual)
                                if (spec["strategy"] == "context" and spec.get("context_output", "json") == "json")
                                else row["raw_output"]
                            )
                        row["screening"] = screen_output(
                            actual["text"],
                            row["text"],
                            generation=row["generation"],
                            source_language=language,
                            target_language=target,
                            protected_terms=spec.get("protected_terms"),
                        )
                    except Exception as exc:  # noqa: BLE001 - Preserve native candidate failures and continue.
                        row["error"] = f"{type(exc).__name__}: {exc}"
                        row["screening"] = {
                            "status": "failed",
                            "requires_review": True,
                            "signals": [
                                {
                                    "code": "generation_or_mapping_failure",
                                    "severity": "error",
                                    "detail": row["error"],
                                }
                            ],
                        }
                    document["units"].append(row)
                    # Preserve completed and defective candidates if a later unit/model crashes.
                    write_json(directory / relative, document)
            if spec["route"] == "via-en" and target != "en":
                document["pivot_artifact_sha256"] = sha256_file(directory / "translation.en.json")
            write_json(directory / relative, document)
            outputs[target] = document
        failures = sum(bool(row["error"]) for doc in outputs.values() for row in doc["units"])
        manifest["screening_summary"] = {
            "failed_units": failures,
            "review_units": sum(
                row["screening"]["requires_review"]
                for doc in outputs.values()
                for row in doc["units"]
            ),
            "note": "Screening is not a semantic accuracy score; raw outputs retained",
        }
        if failures:
            raise RuntimeError(f"{failures} translation units failed; partial/raw outputs retained")
    finally:
        with _measure(manifest, directory, "model_unload"):
            backend.close()


def _asr(source: Path, spec: dict, manifest: dict, directory: Path, factory) -> None:
    from .asr_backends import PARAKEET_LANGUAGES, QWEN_LANGUAGES

    supported = {"parakeet": PARAKEET_LANGUAGES, "qwen-asr": QWEN_LANGUAGES}.get(spec["backend"])
    if supported is not None and spec["language"] not in supported:
        raise ValueError(
            f"Unsupported documented language {spec['language']} for {spec['backend']}"
        )
    metadata = probe_media(source)
    if metadata["error"] or any(s.get("codec_type") == "video" for s in metadata["streams"]):
        raise ValueError("ASR accepts an extracted audio artifact only")
    if sum(s.get("codec_type") == "audio" for s in metadata["streams"]) != 1:
        raise ValueError("ASR needs exactly one audio stream")
    duration = metadata["duration_seconds"]
    if duration is None or duration <= 0:
        raise ValueError("ASR needs a known positive audio duration")
    manifest["audio"] = {
        "sha256": manifest["input"]["sha256"],
        "path": str(source),
        "storage": "read_only_external_reuse",
        "probe": metadata,
        "source_offset_seconds": spec["source_offset"],
    }
    manifest["processed_media_seconds"] = duration
    media_identity = None
    if spec.get("origin_manifest"):
        origin_path = Path(spec["origin_manifest"])
        origin = read_json(origin_path)
        audio_identity = origin.get("audio") or {}
        original = origin.get("input") or {}
        if origin.get("kind") != "run" or audio_identity.get("sha256") != manifest["input"]["sha256"]:
            raise ValueError("Origin manifest does not identify this exact extracted audio")
        if (not original.get("sha256") or original.get("selected_stream_index") is None
                or audio_identity.get("source_offset_seconds") != spec["source_offset"]):
            raise ValueError("Origin manifest needs matching source offset and original stream identity")
        media_identity = {**original, "clip_start_seconds": spec["source_offset"],
                          "clip_duration_seconds": duration}
        manifest["origin"] = {"manifest_sha256": sha256_file(origin_path),
                              "media_identity": media_identity,
                              "note": "Media metadata only; no source transcript or reference read"}
    spec = {**spec, "scratch_dir": str(directory / "scratch")}
    backend = factory(spec["backend"], Path(spec["model_path"]), spec)
    try:
        with _measure(manifest, directory, "model_load"):
            backend.load()
            _record_loaded_model(manifest, backend, spec["backend"])
            if spec["backend"] == "whisper":
                from .runtime_provenance import v1_runtime_provenance

                manifest["runtime"]["v1_runtime"] = v1_runtime_provenance(backend)
        with _measure(manifest, directory, "transcription"):
            value = backend.transcribe(source, spec["language"], duration)
        write_json(
            directory / "transcript.json",
            {
                **value,
                "schema_version": 1,
                "kind": "transcript",
                "input_provenance": "asr_experimental",
                "input_identity": manifest["input"],
                "media_identity": media_identity,
                "source_offset_seconds": spec["source_offset"],
            },
        )
        manifest["artifacts"]["transcript"] = "transcript.json"
    finally:
        with _measure(manifest, directory, "model_unload"):
            backend.close()


def execute(
    directory: Path, *, translation_factory=None, asr_factory=None, av_factory=None
) -> None:
    """Backend injection permits meaningful model-free contract tests."""
    request, manifest = (
        read_json(directory / "request.json"),
        read_json(directory / "manifest.json"),
    )
    spec = request["experiment"]
    source = Path(request["source"])
    started = time.perf_counter()
    manifest.update(status="processing", started_at=utc_now(), configuration=spec)
    try:
        with _scratch(directory / "scratch"):
            with _measure(manifest, directory, "fingerprinting"):
                manifest["input"] = file_identity(source)
                manifest["models"][spec["backend"]] = model_identity(
                    Path(spec["model_path"]), spec["backend"]
                )
                if spec["backend"] in {"nllb", "translategemma"} and not spec.get(
                    "device", "cuda"
                ).startswith("cuda"):
                    manifest["models"][spec["backend"]]["requested_precision"] = "float32"
                manifest["models"][spec["backend"]]["operator_note"] = spec.get("model_note")
            manifest["runtime"] = {"python": sys.version, "packages": {}}
            for name in (
                "torch",
                "transformers",
                "nemo_toolkit",
                "qwen-asr",
                "bitsandbytes",
                "qwen-omni-utils",
                "faster-whisper",
                "stable-ts-whisperless",
                "ctranslate2",
                "huggingface-hub",
                "torchaudio",
                "onnxruntime",
            ):
                try:
                    manifest["runtime"]["packages"][name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    manifest["runtime"]["packages"][name] = None
            manifest["runtime"]["adapter_sha256"] = {
                p.name: sha256_file(p)
                for p in sorted(Path(__file__).parent.glob("*.py"))
            }
            manifest["runtime"]["adapter_sha256_note"] = (
                "Measured by this worker against its benchmark package files, which may be host-mounted. "
                "These hashes do not identify baked application modules or the host plan source snapshot."
            )
            if spec["task"] == "translate":
                _translate(
                    source, spec, manifest, directory, translation_factory or TranslationBackend
                )
            elif spec["task"] == "asr":
                from .asr_backends import ASRBackend

                _asr(source, spec, manifest, directory, asr_factory or ASRBackend)
            elif spec["task"] == "av":
                _av(source, spec, manifest, directory, av_factory)
            else:
                raise ValueError("Unknown experimental task")
            manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        identity = manifest.get("input", {})
        if "mtime_ns" in identity:
            try:
                stat = source.stat()
                if (stat.st_size, stat.st_mtime_ns) != (
                    identity["size_bytes"],
                    identity["mtime_ns"],
                ):
                    manifest.update(status="failed", error="Source changed during experiment")
            except OSError as exc:
                manifest.update(
                    status="failed", error=f"Source unavailable after experiment: {exc}"
                )
        manifest["timings_seconds"]["worker_total"] = time.perf_counter() - started
        manifest["finished_at"] = utc_now()
        from .output_quality import assess_run

        manifest["output_assessment"] = assess_run(directory, manifest)
        write_json(directory / "manifest.json", manifest)


def _av(source: Path, spec: dict, manifest: dict, directory: Path, factory) -> None:
    from .av_backend import AVBackend

    if not 0 < spec["duration"] <= 15 or spec["start"] < 0:
        raise ValueError("AV feasibility requires an explicit interval no longer than 15 seconds")
    candidate = None
    if spec["av_mode"] == "verify-av":
        candidate_path = Path(spec["candidate"])
        candidate = _read_source(candidate_path, candidate=True)
        # Verification accepts only candidate text covering this exact bounded clip.
        candidate_hash = sha256_file(candidate_path)
        manifest["candidate"] = {
            "sha256": candidate_hash,
            "input_provenance": candidate["input_provenance"],
        }
        shutil.copyfile(candidate_path, directory / "candidate.json")
        manifest["artifacts"]["candidate"] = "candidate.json"
    metadata = probe_media(source)
    if metadata["error"]:
        raise ValueError(metadata["error"])
    streams = metadata["streams"]
    index = spec["stream_index"]
    if not any(s["index"] == index and s.get("codec_type") == "audio" for s in streams):
        raise ValueError("Explicit AV stream index must identify an audio stream")
    if not any(s.get("codec_type") == "video" for s in streams):
        raise ValueError("AV feasibility requires a video source")
    duration = metadata["duration_seconds"]
    if duration is None or spec["start"] + spec["duration"] > duration + 0.05:
        raise ValueError("AV interval exceeds known media duration")
    if candidate is not None:
        origin = candidate.get("media_identity") or candidate.get("input_identity") or {}
        if origin.get("sha256") != manifest["input"]["sha256"]:
            raise ValueError("Verification candidate must carry matching original-media lineage")
        if origin.get("selected_stream_index") != index:
            raise ValueError(
                "Verification candidate uses a different or unknown original audio stream"
            )
        offset = candidate.get("source_offset_seconds", origin.get("clip_start_seconds", 0.0))
        left, right = spec["start"] - offset, spec["start"] - offset + spec["duration"]
        available = origin.get("clip_duration_seconds")
        if left < 0 or (available is not None and right > available + 0.05):
            raise ValueError("Verification candidate does not cover the requested media interval")
        if candidate["segments"]:
            candidate = {**candidate, "segments": [
                s for s in candidate["segments"] if s["start"] < right and s["end"] > left]}
            if not candidate["segments"]:
                raise ValueError("Verification needs native candidate segments in this interval")
        elif (not isinstance(candidate.get("text"), str) or not candidate["text"].strip()
              or available is None or abs(left) > .001 or abs(right - available) > .001):
            raise ValueError("Untimed candidate requires an exact whole-clip interval, not a selected subinterval")
        manifest["candidate"]["selected_source_segments"] = len(candidate["segments"])
        manifest["candidate"]["boundary_note"] = (
            "Overlapping source segments included intact; edge words may cross clip bounds"
            if candidate["segments"] else "Untimed text covers this exact whole bounded clip; no timing inferred"
        )
    manifest["input"].update(
        selected_stream_index=index,
        clip_start_seconds=spec["start"],
        clip_duration_seconds=spec["duration"],
    )
    manifest["processed_media_seconds"] = spec["duration"]
    audio, video = directory / "scratch" / "audio.wav", directory / "scratch" / "video.mp4"
    with _measure(manifest, directory, "extraction"):
        manifest["audio_extraction_command"] = extract_clip(
            source, index, audio, spec["start"], spec["duration"]
        )
        import subprocess

        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-i",
            str(source),
            "-ss",
            str(spec["start"]),
            "-t",
            str(spec["duration"]),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            "fps=1,scale=448:448:force_original_aspect_ratio=decrease",
            "-c:v",
            "libx264",
            str(video),
        ]
        if spec["av_mode"] != "recognize-audio":
            subprocess.run(command, check=True, capture_output=True)
            manifest["video_extraction_command"] = command
        manifest["bounded_inputs"] = {
            "audio": file_identity(audio),
            "video": file_identity(video) if video.exists() else None,
        }
    backend = (factory or AVBackend)("omni", Path(spec["model_path"]), spec)
    try:
        with _measure(manifest, directory, "model_load"):
            backend.load()
            _record_loaded_model(manifest, backend, spec["backend"])
        with _measure(manifest, directory, "audiovisual_inference"):
            result = backend.recognize(audio, video if video.exists() else None, candidate)
        write_json(
            directory / "audiovisual.json",
            {
                "schema_version": 1,
                "kind": "audiovisual_candidate",
                "mode": spec["av_mode"],
                "language": spec["language"],
                **result,
                "accuracy_note": "Model hypothesis/verification only; no independent correctness evidence",
            },
        )
        manifest["artifacts"]["audiovisual"] = "audiovisual.json"
    finally:
        with _measure(manifest, directory, "model_unload"):
            backend.close()
