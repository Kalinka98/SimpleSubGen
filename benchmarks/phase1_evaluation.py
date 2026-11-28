"""Reference-backed scoring for isolated candidates, with no inference or writes.

References enter only this evaluation path. Translated source spans never become
target alignment, and audiovisual verification prose never becomes a transcript.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .artifacts import artifact_path, read_json, sha256_file, validate_segments
from .evaluation import _intervals, _overlaps, _timing, normalize, text_metrics

_IDENTITY_FIELDS = (
    "sha256",
    "audio_sha256",
    "media_sha256",
    "source_transcript_sha256",
    "selected_stream_index",
    "clip_start_seconds",
    "clip_duration_seconds",
    "source_offset_seconds",
)


def _task(manifest: dict) -> str | None:
    experiment = manifest.get("experiment") or manifest.get("configuration") or {}
    return experiment.get("task") or {
        "experiment-asr": "asr",
        "experiment-translate": "translate",
        "experiment-av": "av",
    }.get(manifest.get("mode"))


def _identity(manifest: dict, document: dict, task: str) -> dict:
    source = manifest.get("input") or {}
    audio = manifest.get("audio") or {}
    config = manifest.get("configuration") or manifest.get("experiment") or {}
    identity = {key: source.get(key) for key in _IDENTITY_FIELDS}
    identity["source_offset_seconds"] = document.get(
        "source_offset_seconds", audio.get("source_offset_seconds", config.get("source_offset"))
    )
    if task == "asr":
        identity["audio_sha256"] = audio.get("sha256") or source.get("sha256")
    elif task == "translate":
        identity["source_transcript_sha256"] = document.get(
            "source_transcript_sha256"
        ) or source.get("sha256")
    elif task == "av":
        identity["media_sha256"] = source.get("sha256")
        for field, option in (
            ("clip_start_seconds", "start"),
            ("clip_duration_seconds", "duration"),
        ):
            if identity.get(field) is None:
                identity[field] = config.get(option)
    return identity


def _check_identity(reference: dict, identity: dict) -> None:
    declared = reference.get("input_identity")
    if declared is None:
        return
    if not isinstance(declared, dict):
        raise TypeError("Reference input_identity must be an object")
    for key in _IDENTITY_FIELDS:
        if key not in declared:
            continue
        if identity.get(key) is None:
            raise ValueError(f"Cannot verify reference input identity field: {key}")
        if declared[key] != identity[key]:
            raise ValueError(f"Reference input identity mismatch: {key}")


def _reference_text(reference: dict) -> tuple[str, list[dict]]:
    if "segments" in reference:
        segments = validate_segments(reference["segments"])
        if any(segment["start"] < 0 or segment["end"] <= segment["start"] for segment in segments):
            raise ValueError("Reference segment times must be nonnegative and increasing")
        # A separately supplied text can include material absent from the timed
        # segments. This is acceptable without exclusions, but not for exclusion.
        text = reference.get("text", " ".join(segment["text"] for segment in segments))
    else:
        segments, text = [], reference.get("text")
    if not isinstance(text, str):
        raise TypeError("Reference needs text or a list of timed segments")
    return text, segments


def _load_reference(path: Path | None, report: dict) -> dict | None:
    if path is None:
        report["reference_status"] = "not_supplied"
        return None
    try:
        reference = read_json(path)
        report["reference_sha256"] = sha256_file(path)
        if reference.get("kind") != "reference":
            raise ValueError(
                "Expected kind=reference; generated candidate transcripts are not references"
            )
        if not isinstance(reference.get("language"), str) or not reference["language"]:
            raise ValueError("Reference needs its verified source language")
        _reference_text(reference)
        _intervals(reference.get("unintelligible_intervals"))
        translations = reference.get("translations", {})
        if not isinstance(translations, dict):
            raise TypeError("Reference translations must be an object keyed by language")
        for language, translation in translations.items():
            if not isinstance(translation, dict) or translation.get("language") != language:
                raise ValueError("Each translation reference needs its matching language")
            if translation.get("kind", "reference") != "reference":
                raise ValueError("Translation evaluation requires an independent reference")
            _reference_text(translation)
            _intervals(translation.get("unintelligible_intervals"))
        report["reference_status"] = "supplied"
        return reference
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        report["reference_status"] = "invalid"
        report["issues"].append(f"Reference unavailable: {exc}")
        return None


def _output(document: dict, digest: str) -> dict:
    return {
        "language": document.get("language"),
        "artifact_sha256": digest,
        "input_provenance": document.get("input_provenance"),
        "native_evidence": document.get("native_evidence"),
        "metrics": None,
        "timing": None,
        "reason": "No independent matching-language reference supplied",
        "timing_reason": "No independently referenced native candidate timing",
    }


def _selected_reference(reference: dict | None, output: dict, task: str) -> dict | None:
    if reference is None:
        return None
    selected = (
        (reference.get("translations") or {}).get(output.get("language"), reference)
        if (task == "translate")
        else reference
    )
    return selected if selected.get("language") == output.get("language") else None


def _score_transcript(document: dict, output: dict, selected: dict) -> None:
    from .reference_evaluation import reference_quality, subtitle_measures

    output["reference_quality"] = reference_quality(selected)
    output["score_label"] = ("verbatim_wer_cer" if output["reference_quality"]["verbatim"]
                             else "approximate_subtitle_wer_cer")
    reference_text, refs = _reference_text(selected)
    segments = validate_segments(document.get("segments", []))
    hypothesis = document.get("text", " ".join(segment["text"] for segment in segments))
    if not isinstance(hypothesis, str):
        raise TypeError("Candidate transcript text must be a string")
    excluded = _intervals(selected.get("unintelligible_intervals"))
    if excluded:
        # Chunk offsets are not acoustic timestamps. An unaligned text string
        # cannot safely exclude selected time intervals from an error score.
        if not refs or not segments:
            output["reason"] = (
                "Unintelligible intervals cannot be excluded from unaligned candidate/reference text"
            )
            return
        if normalize(reference_text) != normalize(
            " ".join(segment["text"] for segment in refs)
        ) or normalize(hypothesis) != normalize(" ".join(segment["text"] for segment in segments)):
            output["reason"] = (
                "Timed segments do not cover all text; unintelligible intervals cannot be safely excluded"
            )
            return
        scored_refs = [segment for segment in refs if not _overlaps(segment, excluded)]
        scored_hypothesis = [segment for segment in segments if not _overlaps(segment, excluded)]
        reference_text = " ".join(segment["text"] for segment in scored_refs)
        hypothesis = " ".join(segment["text"] for segment in scored_hypothesis)
        output["excluded_unintelligible_segments"] = {
            "reference": len(refs) - len(scored_refs),
            "hypothesis": len(segments) - len(scored_hypothesis),
            "method": "Exclude whole native segments overlapping annotated intervals",
        }
        refs, segments = scored_refs, scored_hypothesis
    output["metrics"] = text_metrics(reference_text, hypothesis)
    output["subtitle"] = subtitle_measures({**selected, "segments": refs}, segments)
    output["reason"] = None
    output["score_interpretation"] = (
        "Lexical error against the separately supplied reference, not proof of reference accuracy"
    )
    if refs and segments:
        output["timing"] = _timing(refs, segments)
        output["timing_reason"] = None
    else:
        output["timing_reason"] = (
            "Reference or candidate lacks native segment timestamps; no timing invented"
        )


def _score_translation(document: dict, output: dict, selected: dict, reference: dict) -> None:
    from .reference_evaluation import reference_quality, translation_metrics

    output["reference_quality"] = reference_quality(selected)
    output["timing_reason"] = (
        "Translation-unit times are source spans, not target alignment; timing is unscored"
    )
    if _intervals(reference.get("unintelligible_intervals")) or _intervals(
        selected.get("unintelligible_intervals")
    ):
        output["reason"] = (
            "Unintelligible intervals require verified source-to-reference mapping; whole-text MT scoring unavailable"
        )
        return
    units = document.get("units")
    if not isinstance(units, list) or any(not isinstance(unit, dict) for unit in units):
        raise ValueError("Experimental translations need a list of unit objects")
    if any(
        unit.get("error") or unit.get("status") == "failed" or not isinstance(unit.get("text"), str)
        for unit in units
    ):
        output["reason"] = (
            "Failed or incomplete translation units prevent whole-text scoring; defective candidates retained"
        )
        return
    reference_text, _ = _reference_text(selected)
    hypothesis = " ".join(unit["text"] for unit in units)
    output["metrics"] = text_metrics(reference_text, hypothesis)
    output["translation_metrics"] = translation_metrics(reference_text, hypothesis)
    output["score_label"] = "translation_lexical_distance_not_asr_accuracy"
    output["reason"] = None
    output["score_interpretation"] = (
        "Whole-text lexical distance only; valid alternative translations may score poorly. "
        "This does not measure faithfulness or naturalness."
    )


def evaluate_experiment(run_dir: Path, reference_path: Path | None = None) -> dict[str, Any]:
    """Evaluate saved candidates read-only; absent/invalid references leave null scores."""
    run_dir = Path(run_dir).resolve()
    reference_path = Path(reference_path).resolve() if reference_path is not None else None
    report = {
        "schema_version": 1,
        "kind": "phase1_evaluation",
        "run_directory": str(run_dir),
        "reference_path": str(reference_path) if reference_path else None,
        "outputs": {},
        "issues": [],
        "limitations": [
            "The evaluator must independently verify reference speech, edition, language and input-relative timeline.",
            "A reference's kind is a contract, not automatic proof that its text was human verified.",
            "Italian without independent references remains qualitative; model corrections are hypotheses.",
            "Translation lexical scores do not establish meaning preservation or naturalness.",
            "Audiovisual verification is model opinion, never an independently verified transcription.",
        ],
    }
    try:
        manifest = read_json(run_dir / "manifest.json")
        if manifest.get("kind") != "run":
            raise ValueError("Expected a benchmark run manifest")
        task = _task(manifest)
        if task not in {"asr", "translate", "av"}:
            raise ValueError("Expected a Phase 1 asr, translate or av experiment")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return {**report, "status": "unreadable", "error": str(exc)}
    for key in (
        "run_id",
        "status",
        "error",
        "experiment",
        "configuration",
        "input",
        "models",
        "timings_seconds",
        "resources",
    ):
        report[key] = manifest.get(key)
    report["task"] = task
    reference = _load_reference(reference_path, report)
    artifacts = manifest.get("artifacts") or {}
    if task == "translate":
        documents = {
            f"translation:{language}": relative
            for language, relative in (artifacts.get("translations") or {}).items()
        }
    elif task == "asr":
        documents = {"transcript": artifacts["transcript"]} if artifacts.get("transcript") else {}
    else:
        documents = {
            name: artifacts[name]
            for name in (
                "audiovisual",
                "recognition",
                "verification",
                "av_output",
                "transcript",
            )
            if artifacts.get(name)
        }
    for name, relative in documents.items():
        try:
            path = artifact_path(run_dir, relative)
            document = read_json(path)
            expected_kind = "translation" if task == "translate" else "transcript"
            if task != "av" and document.get("kind") != expected_kind:
                raise ValueError(f"Expected {expected_kind} candidate artifact")
            output = _output(document, sha256_file(path))
            report["outputs"][name] = output
            if task == "translate":
                output["timing_reason"] = (
                    "Translation-unit times describe source spans only; target timing is unscored"
                )
                output["unit_count"] = len(document.get("units", []))
            elif task != "av":
                output["segment_count"] = len(validate_segments(document.get("segments", [])))
            config = manifest.get("configuration") or manifest.get("experiment") or {}
            mode = document.get("mode", config.get("av_mode"))
            if task == "av" and (
                mode == "verify-av"
                or config.get("av_mode") == "verify-av"
                or name == "verification"
            ):
                output["reason"] = (
                    "Audiovisual verification contains proposed corrections or verdicts, not reference-scored transcript text"
                )
                output["timing_reason"] = "Verification has no acoustic alignment"
                continue
            if task == "av" and mode not in {"recognize-audio", "recognize-av"}:
                output["reason"] = (
                    "Unknown audiovisual mode; cannot establish that output is a recognition transcript"
                )
                continue
            selected = _selected_reference(reference, output, task)
            if selected is None:
                continue
            identity = _identity(manifest, document, task)
            _check_identity(reference, identity)
            if selected is not reference:
                _check_identity(selected, identity)
            if task == "translate":
                _score_translation(document, output, selected, reference)
            else:
                _score_transcript(document, output, selected)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            report["issues"].append(f"{name}: {exc}")
            if name in report["outputs"]:
                report["outputs"][name].update(metrics=None, timing=None, reason=str(exc))
    if not documents:
        report["issues"].append(
            "No candidate artifacts recorded; the experiment may have failed before generation"
        )
    return report
