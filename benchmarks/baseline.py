"""Thin adapter around V1 components. No scanner, scheduler or database is imported."""

from __future__ import annotations

import gc
import importlib.metadata
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from .artifacts import (
    file_identity, read_json, read_transcript, sha256_file, utc_now, write_json,
)
from .inspection import probe_media


def _components():
    # These imports happen only in an explicitly requested inference worker.
    from config.loader import load_config
    from core.languages import get_language
    from core.models import Segment, SubtitleDocument, TranscriptionResult
    from media.extractor import AudioExtractor
    from media.inspector import MediaInspector
    from media.selector import AudioSelector
    from subtitles.writer import SubtitleWriter
    from transcription.transcriber import WhisperTranscriber
    from translation.translator import NLLBTranslator

    return SimpleNamespace(
        load_config=load_config, get_language=get_language, Segment=Segment,
        SubtitleDocument=SubtitleDocument, TranscriptionResult=TranscriptionResult,
        AudioExtractor=AudioExtractor, MediaInspector=MediaInspector, AudioSelector=AudioSelector,
        SubtitleWriter=SubtitleWriter, WhisperTranscriber=WhisperTranscriber,
        NLLBTranslator=NLLBTranslator,
    )


def _synchronize() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def _measure(manifest: dict, run_dir: Path, name: str):
    _synchronize()
    started = time.perf_counter()
    try:
        yield
    finally:
        # V1 operations return host-side results. Synchronize the torch context too,
        # without claiming this measures other CUDA contexts or background workloads.
        try:
            _synchronize()
        finally:
            manifest["timings_seconds"][name] = (
                manifest["timings_seconds"].get(name, 0) + time.perf_counter() - started
            )
            write_json(run_dir / "manifest.json", manifest)


@contextmanager
def _loaded(factory, name: str, manifest: dict, run_dir: Path):
    instance = factory()
    with _measure(manifest, run_dir, f"{name}_load"):
        model = instance.__enter__()
    try:
        yield model
    finally:
        with _measure(manifest, run_dir, f"{name}_unload"):
            instance.__exit__(*sys.exc_info())


@contextmanager
def _scratch(directory: Path):
    directory.mkdir(exist_ok=False)
    previous = tempfile.tempdir
    tempfile.tempdir = str(directory)
    try:
        yield
    finally:
        tempfile.tempdir = previous
        shutil.rmtree(directory, ignore_errors=True)


def extract_clip(
    source: Path, stream_index: int, destination: Path, start: float, duration: float | None,
) -> list[str]:
    """Accurate output seeking, native channels/rate, V1's PCM s16le codec."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite extraction destination: {destination}")
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(source.resolve()),
        "-ss", str(start), "-map", f"0:{stream_index}", "-vn", "-sn", "-dn",
    ]
    if duration is not None:
        command.extend(["-t", str(duration)])
    command.extend(["-acodec", "pcm_s16le", str(destination)])
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return command


def _model_identity(model: str, backend: str) -> dict:
    local = Path(model).expanduser()
    revision = local.name if local.is_dir() and re.fullmatch(r"[0-9a-f]{40}", local.name) else None
    return {
        "requested_model": model, "backend": backend,
        "revision": revision,
        "revision_note": None if revision else (
            "V1 does not expose its loaded revision; use an immutable local snapshot path"
        ),
        "local_path": str(local.resolve()) if local.is_dir() else None,
        "precision": "float16",
    }


def _configuration(config) -> dict:
    return {
        "whisper_model": config.whisper.model, "device": config.whisper.device,
        "nllb_model": config.nllb.model,
        "target_languages": [lang.iso639_1 for lang in config.languages.targets],
        "preferred_audio_languages": [
            lang.iso639_1 for lang in config.languages.preferred_audio_languages
        ],
        "subtitle_suffix": config.output.subtitle_suffix,
        "whisper_compute_type": "float16", "whisper_beam_size": 5,
        "whisper_vad": True, "nllb_max_length": 512, "nllb_truncation": True,
        "timing_adjustment": "unchanged V1 reading-duration extension",
    }


def _document(document, kind: str, identity: dict, **extra) -> dict:
    language = getattr(document, "language", None) or document.source_language
    return {
        "schema_version": 1, "kind": kind, "language": language.iso639_1,
        "segments": [asdict(segment) for segment in document.segments],
        "input_identity": identity, **extra,
    }


def _transcribe(audio: Path, language, deps, extractor, manifest: dict, run_dir: Path):
    sample = None
    if language is None:
        with _measure(manifest, run_dir, "language_sample_extraction"):
            sample = extractor.extract_language_sample(audio)
    with _loaded(deps.WhisperTranscriber, "whisper", manifest, run_dir) as transcriber:
        if sample is not None:
            with _measure(manifest, run_dir, "language_detection"):
                language = transcriber.detect_language(sample)
        with _measure(manifest, run_dir, "transcription"):
            transcription = transcriber.transcribe(audio, language=language)
    manifest["language_evidence"] = {
        "language_supplied_to_asr": language.iso639_1 if language else None,
        "result_language": transcription.source_language.iso639_1,
        "detection_performed": sample is not None,
        "probabilities": None, "note": "V1 does not return language probabilities",
    }
    path = run_dir / "transcript.json"
    write_json(path, _document(
        transcription, "transcript", manifest["input"], input_provenance="asr_v1",
        unavailable_native_evidence=["word_timestamps", "confidence", "speaker"],
        evidence_note="V1 returns segment text/times only; no evidence has been synthesized",
    ))
    manifest["artifacts"]["transcript"] = path.name
    return transcription, path


def _translate(transcription, transcript_path: Path, targets, deps, manifest: dict, run_dir: Path):
    writer = deps.SubtitleWriter()
    staging = run_dir / "scratch" / "subtitles"
    staging.mkdir()
    output_dir = run_dir / "subtitles"
    output_dir.mkdir()
    source = read_transcript(transcript_path)
    source_hash = sha256_file(transcript_path)
    translator_context = None
    translator = None
    try:
        for target in targets:
            if target == transcription.source_language:
                document = deps.SubtitleDocument(language=target, segments=transcription.segments)
                method = "source_reuse"
            else:
                if translator is None:
                    translator_context = _loaded(deps.NLLBTranslator, "nllb", manifest, run_dir)
                    translator = translator_context.__enter__()
                with _measure(manifest, run_dir, f"translation_{target.iso639_1}"):
                    document = translator.translate(transcription, target)
                method = "nllb_v1_direct"
            artifact = f"translation.{target.iso639_1}.json"
            write_json(run_dir / artifact, _document(
                document, "translation", source.get("input_identity", manifest["input"]),
                source_transcript_sha256=source_hash,
                input_provenance=source["input_provenance"], method=method,
            ))
            manifest["artifacts"]["translations"][target.iso639_1] = artifact
            with _measure(manifest, run_dir, f"writing_{target.iso639_1}"):
                # Only the destination changes. V1 serialization remains byte-for-byte intact.
                staged = writer.write(document, staging / "sample.mkv")
                destination = output_dir / staged.name
                if destination.exists():
                    raise FileExistsError(destination)
                staged.replace(destination)
                manifest["artifacts"]["subtitles"][target.iso639_1] = str(
                    destination.relative_to(run_dir)
                )
    finally:
        if translator_context is not None and translator is not None:
            translator_context.__exit__(*sys.exc_info())


def execute(run_dir: Path, deps=None) -> None:
    """Run exactly one request. Injection is only for controlled, model-free tests."""
    request = read_json(run_dir / "request.json")
    manifest = read_json(run_dir / "manifest.json")
    source = Path(request["source"])
    manifest.update(status="processing", started_at=utc_now())
    started = time.perf_counter()
    try:
        with _scratch(run_dir / "scratch"):
            with _measure(manifest, run_dir, "fingerprinting"):
                manifest["input"] = file_identity(source)
            manifest["input"].update(
                clip_start_seconds=request["start"], clip_duration_seconds=request["duration"],
                selected_stream_index=None,
            )
            with _measure(manifest, run_dir, "dependency_import"):
                deps = deps or _components()
            with _measure(manifest, run_dir, "configuration"):
                config = deps.load_config()
                manifest["configuration"] = _configuration(config)
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", config.output.subtitle_suffix):
                    raise ValueError("Unsafe subtitle suffix; path separators are not allowed")
            manifest["models"] = {
                "whisper": _model_identity(config.whisper.model, "stable-ts/faster-whisper"),
                "nllb": _model_identity(config.nllb.model, "transformers"),
            }
            manifest["runtime"] = {
                "python": sys.version,
                "packages": {},
                "repository_commit": subprocess.run(
                    ["git", "rev-parse", "HEAD"], text=True, capture_output=True,
                    cwd=Path(__file__).resolve().parents[1], timeout=10,
                ).stdout.strip() or None,
            }
            repository = Path(__file__).resolve().parents[1]
            sources = [repository / "workers/worker.py", repository / "pyproject.toml",
                       repository / "uv.lock"]
            for package in ("benchmarks", "config", "core", "media", "subtitles",
                            "transcription", "translation"):
                sources.extend(sorted((repository / package).glob("*.py")))
            manifest["runtime"]["source_sha256"] = {
                str(path.relative_to(repository)): sha256_file(path) for path in sources
            }
            for package in ("torch", "transformers", "faster-whisper", "stable-ts-whisperless"):
                try:
                    manifest["runtime"]["packages"][package] = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    manifest["runtime"]["packages"][package] = None
            targets = config.languages.targets if request["targets"] is None else [
                deps.get_language(code.strip()) for code in request["targets"].split(",")
            ]
            if not targets or len(set(lang.iso639_1 for lang in targets)) != len(targets):
                raise ValueError("Targets must be nonempty and unique")
            manifest["configuration"]["target_languages"] = [lang.iso639_1 for lang in targets]
            mode = request["mode"]
            extractor = deps.AudioExtractor()
            if mode == "translate":
                value = read_transcript(source)
                transcript_path = run_dir / "source-transcript.json"
                shutil.copyfile(source, transcript_path)
                manifest["artifacts"]["translation_input"] = transcript_path.name
                transcription = deps.TranscriptionResult(
                    source_language=deps.get_language(value["language"]),
                    segments=[deps.Segment(**item) for item in value["segments"]],
                )
            else:
                with _measure(manifest, run_dir, "inspection"):
                    metadata = probe_media(source)
                    if metadata["error"]:
                        raise ValueError(metadata["error"])
                    write_json(run_dir / "probe.json", {"schema_version": 1, **metadata})
                language = None
                if mode == "run":
                    with _measure(manifest, run_dir, "selection"):
                        tracks = deps.MediaInspector().inspect(source)
                        selector = deps.AudioSelector()
                        selected = selector.select(tracks)
                        manifest["audio_tracks"] = [
                            {**asdict(track), "language": track.language.iso639_1
                             if track.language else None, "score": selector.score_audio(track)}
                            for track in tracks
                        ]
                        manifest["input"]["selected_stream_index"] = selected.index
                    language = selected.language
                    audio = run_dir / "audio.wav"
                    with _measure(manifest, run_dir, "extraction"):
                        if request["start"] != 0 or request["duration"] is not None:
                            known_duration = metadata["duration_seconds"]
                            requested_end = request["start"] + (request["duration"] or 0)
                            if known_duration is not None and (
                                request["start"] >= known_duration
                                or requested_end > known_duration + 0.05
                            ):
                                raise ValueError("Requested clip exceeds media duration")
                            manifest["extraction_command"] = extract_clip(
                                source, selected.index, audio, request["start"], request["duration"]
                            )
                            manifest["sample_scope"] = "clip"
                        else:
                            shutil.move(str(extractor.extract(source, selected)), audio)
                            manifest["sample_scope"] = "complete_file"
                else:
                    if sum(stream.get("codec_type") == "audio"
                           for stream in metadata.get("streams", [])) > 1:
                        raise ValueError("transcribe needs single-stream audio; use run for track selection")
                    audio = run_dir / ("audio" + source.suffix)
                    with _measure(manifest, run_dir, "audio_copy"):
                        shutil.copyfile(source, audio)
                    language = deps.get_language(request["language"]) if request["language"] else None
                    manifest["sample_scope"] = "audio_input"
                manifest["artifacts"]["audio"] = audio.name
                with _measure(manifest, run_dir, "audio_fingerprinting"):
                    manifest["audio"] = {
                        "sha256": sha256_file(audio), "variant": "original_unenhanced",
                        "probe": probe_media(audio), "source_offset_seconds": request["start"],
                    }
                manifest["processed_media_seconds"] = manifest["audio"]["probe"]["duration_seconds"]
                transcription, transcript_path = _transcribe(
                    audio, language, deps, extractor, manifest, run_dir
                )
            if mode != "transcribe":
                _translate(transcription, transcript_path, targets, deps, manifest, run_dir)
            manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        gc.collect()
        original = manifest.get("input", {})
        if "mtime_ns" in original:
            try:
                current = source.stat()
                if (current.st_size, current.st_mtime_ns) != (
                    original["size_bytes"], original["mtime_ns"]
                ):
                    manifest.update(status="failed", error="Source changed during benchmark")
            except OSError as exc:
                manifest.update(status="failed", error=f"Source unavailable after benchmark: {exc}")
        elapsed = time.perf_counter() - started
        manifest["timings_seconds"]["worker_total"] = elapsed
        seconds = manifest.get("processed_media_seconds")
        manifest["active_rtf"] = elapsed / seconds if seconds else None
        manifest["rtf_note"] = "One unique media duration; includes loading and fingerprinting"
        manifest["finished_at"] = utc_now()
        write_json(run_dir / "manifest.json", manifest)
