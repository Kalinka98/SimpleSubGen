"""Dataset evaluation on saved artifacts only. Never imports an inference adapter."""

from __future__ import annotations

import copy
import importlib.metadata
from pathlib import Path

from .artifacts import artifact_path, read_json, sha256_file, validate_segments
from .evaluation import _coverage, _intervals, _overlaps, _timing, normalize, text_metrics
from .phase1_evaluation import _check_identity, _reference_text
from .screening import screen_output

QUALITY_TIERS = {"unverified_embedded", "human_reviewed_subtitle", "verified_verbatim"}
METHODOLOGIES = ("legacy-v1", "dialogue-v1")


def methodology_identity(methodology: str) -> dict:
    if methodology not in METHODOLOGIES:
        raise ValueError(f"Unknown evaluation methodology: {methodology}")
    from . import evaluation

    result = {
        "id": methodology,
        "lexical_normalization": "NFC, casefold, punctuation-to-space, collapsed whitespace; unchanged v1",
        "lexical_implementation_sha256": sha256_file(Path(evaluation.__file__)),
        "reference_quality_policy": "Input tier is preserved; text transformations do not verify speech",
        "raw_metric_scope": "Evaluation text after existing unintelligible-interval exclusions, before lexical normalization",
    }
    if methodology == "dialogue-v1":
        from . import dialogue_normalization

        result.update(
            parser_implementation_sha256=sha256_file(Path(dialogue_normalization.__file__)),
            raw_metric_scope="Dialogue-parser output after existing unintelligible-interval exclusions, before unchanged lexical normalization",
        )
    return result


def _unchanged_text_audit(text: str) -> dict:
    return {
        "methodology": "legacy-v1", "text": text, "transformations": [], "uncertainties": [],
        "summary": {
            "original_raw_words": len(text.split()), "transformed_raw_words": len(text.split()),
            "original_normalized_words": len(normalize(text).split()),
            "transformed_normalized_words": len(normalize(text).split()),
        },
        "note": "No subtitle formatting or annotation cleanup; historical scoring behavior",
    }


def reference_quality(reference: dict) -> dict:
    tier = reference.get("quality_tier", "unverified_embedded")
    if tier not in QUALITY_TIERS:
        raise ValueError("Unknown reference quality_tier")
    result = {
        "tier": tier,
        "verbatim": tier == "verified_verbatim",
        "approximate": tier != "verified_verbatim",
        "interpretation": "WER/CER against manually verified verbatim transcription"
        if tier == "verified_verbatim"
        else "Approximate distance against subtitle text; omissions and non-dialogue annotations may differ from speech",
    }
    if "evaluation_provenance" in reference:
        provenance = reference["evaluation_provenance"]
        if (
            not isinstance(provenance, dict)
            or provenance.get("cohort") != "ai_assisted_text_review"
            or tier != "unverified_embedded"
            or any(provenance.get(key) is not False for key in (
                "human_reviewed", "audio_verified", "verified_verbatim"
            ))
        ):
            raise ValueError("AI-assisted evaluation provenance cannot declare human or verbatim verification")
        result["evaluation_provenance"] = copy.deepcopy(provenance)
    return result


def translation_metrics(reference: str, hypothesis: str) -> dict:
    """Optional SacreBLEU, no downloads. One whole-scene pair avoids invented alignment."""
    result = {
        "chrf_plus_plus": None,
        "bleu": None,
        "signature": None,
        "reason": None,
        "unit": "Whole-scene text, a single pair; not cue-aligned corpus BLEU",
        "semantic": {"score": None, "reason": "No separately prepared semantic evaluator selected"},
    }
    try:
        from sacrebleu.metrics import BLEU, CHRF
    except ImportError:
        result["reason"] = (
            "Optional sacrebleu is unavailable; install the isolated evaluation environment"
        )
        return result
    if not reference.strip():
        result["reason"] = "Empty reference; lexical scores are undefined"
        return result
    chrf = CHRF(char_order=6, word_order=2, beta=2)
    bleu = BLEU(tokenize="13a", effective_order=True)
    result.update(
        chrf_plus_plus=chrf.corpus_score([hypothesis], [[reference]]).score,
        bleu=bleu.corpus_score([hypothesis], [[reference]]).score,
        signature={
            "chrf_plus_plus": str(chrf.get_signature()),
            "bleu": str(bleu.get_signature()),
            "package_version": importlib.metadata.version("sacrebleu"),
        },
    )
    return result


def subtitle_measures(reference: dict, segments: list[dict]) -> dict:
    """Cue-span proxies; no claim of acoustic synchronization or speech coverage."""
    if not segments:
        return {
            "cue_count": 0,
            "readability_counts": None,
            "maximum_characters_per_second": None,
            "synchronization": None,
            "reference_cue_coverage": None,
            "annotated_speech_coverage": None,
            "reason": "No candidate cue/native timestamps; coverage and readability cannot be measured",
        }
    refs = validate_segments(reference.get("segments", []))
    cps, counts = (
        [],
        {
            "nonpositive_duration": 0,
            "overlap": 0,
            "long_line": 0,
            "too_many_lines": 0,
            "negative_timestamp": 0,
            "cps_above_17": 0,
            "cps_above_20": 0,
        },
    )
    furthest = None
    for segment in segments:
        start, end, text = segment["start"], segment["end"], segment["text"]
        counts["nonpositive_duration"] += end <= start
        counts["negative_timestamp"] += start < 0 or end < 0
        counts["overlap"] += furthest is not None and start < furthest
        furthest = max(end, furthest) if furthest is not None else end
        lines = text.splitlines()
        counts["long_line"] += any(len(line) > 42 for line in lines)
        counts["too_many_lines"] += len(lines) > 2
        if end > start:
            value = sum(len(line) for line in lines) / (end - start)
            cps.append(value)
            counts["cps_above_17"] += value > 17
            counts["cps_above_20"] += value > 20
    proxy = _coverage(
        {"speech_intervals": [[s["start"], s["end"]] for s in refs if s["end"] > s["start"]]},
        segments,
    )
    annotated = _coverage(reference, segments)
    return {
        "cue_count": len(segments),
        "readability_counts": counts,
        "maximum_characters_per_second": max(cps) if cps else None,
        "synchronization": _timing(refs, segments) if refs and segments else None,
        "reference_cue_coverage": proxy,
        "annotated_speech_coverage": annotated,
        "note": "Subtitle-span coverage is a proxy, not speech completeness; synchronization scores exact text matches only",
    }


def _candidate_text(document: dict) -> tuple[str, list[dict]]:
    segments = validate_segments(document.get("segments", []))
    if "units" in document:
        units = document["units"]
        if not isinstance(units, list) or any(
            not isinstance(u, dict) or u.get("error") or not isinstance(u.get("text"), str)
            for u in units
        ):
            raise ValueError("Incomplete translation units cannot be scored as complete text")
        return " ".join(u["text"] for u in units), []
    text = document.get("text", " ".join(s["text"] for s in segments))
    if not isinstance(text, str):
        raise TypeError("Candidate needs text or timed segments")
    return text, segments


def _identity(document: dict, manifest: dict | None) -> dict:
    source = (manifest or {}).get("input") or {}
    native = document.get("input_identity") or {}
    media = document.get("media_identity") or {}
    audio = (manifest or {}).get("audio") or {}
    return {
        **source,
        **native,
        "audio_sha256": audio.get("sha256") or native.get("audio_sha256") or native.get("sha256"),
        "media_sha256": media.get("sha256") or native.get("media_sha256"),
        "source_transcript_sha256": document.get("source_transcript_sha256"),
        "source_offset_seconds": document.get("source_offset_seconds"),
    }


def evaluate_candidate(
    candidate_path: Path,
    reference_path: Path,
    mode: str,
    *,
    source_path: Path | None = None,
    run_dir: Path | None = None,
    methodology: str = "legacy-v1",
    prepared_plan_path: Path | None = None,
    prepared_job_id: str | None = None,
) -> dict:
    if mode not in {"asr-only", "translation-only", "end-to-end"}:
        raise ValueError("Unknown evaluation mode")
    report = {
        "schema_version": 1,
        "kind": "dataset_evaluation",
        "mode": mode,
        "metrics": None,
        "subtitle": None,
        "repetition": None,
        "issues": [],
        "limitations": [
            "Lexical similarity does not establish translation accuracy.",
            "Embedded and reviewed subtitles can omit speech or contain SDH annotations.",
            "No semantic model is loaded and no inference is performed by this command.",
        ],
    }
    try:
        prepared_binding = None
        if prepared_plan_path is not None or prepared_job_id is not None:
            if mode != "translation-only" or prepared_plan_path is None or not prepared_job_id or run_dir is None:
                raise ValueError("Prepared evaluation requires translation-only mode, plan, job ID and run")
            from .prepared_translation_evaluation import bind_prepared_translation

            prepared_binding = bind_prepared_translation(prepared_plan_path, prepared_job_id, run_dir)
            if candidate_path.resolve() != Path(prepared_binding["candidate"]["path"]):
                raise ValueError("Prepared evaluation candidate differs from the explicitly bound run")
            allowed_sources = {
                Path(prepared_binding[key]["path"]).resolve()
                for key in ("transcript", "copied_transcript")
            }
            if source_path is None or source_path.resolve() not in allowed_sources:
                raise ValueError("Prepared evaluation source must be the exact original or saved English export")
            report["prepared_translation_binding"] = prepared_binding
        report["evaluation_methodology"] = methodology_identity(methodology)
        if methodology != "legacy-v1" and mode != "asr-only":
            raise ValueError("Dialogue normalization is currently defined for ASR-only evaluation")
        document, reference = read_json(candidate_path), read_json(reference_path)
        if reference.get("kind") != "reference":
            raise ValueError("Evaluation requires an independent kind=reference artifact")
        if document.get("kind") not in {"transcript", "translation"}:
            raise ValueError("Candidate must be a saved transcript or translation")
        report.update(
            candidate_sha256=sha256_file(candidate_path),
            reference_sha256=sha256_file(reference_path),
            reference_quality=reference_quality(reference),
        )
        language = "en" if mode == "asr-only" else "bg"
        if document.get("language") != language or reference.get("language") != language:
            raise ValueError(f"{mode} requires {language} candidate and reference")
        if (mode == "asr-only") != (document.get("kind") == "transcript"):
            raise ValueError(
                "ASR-only expects a transcript; translation modes expect a translation"
            )
        if mode == "asr-only" and document.get("input_provenance") not in {
            "asr_v1",
            "asr_experimental",
        }:
            raise ValueError("ASR-only requires generated recognition, never a corrected reference")
        manifest = read_json(run_dir / "manifest.json") if run_dir else None
        if manifest:
            # Prove the selected artifact belongs to this run before using its lineage.
            outputs = manifest.get("artifacts") or {}
            relative_paths = list((outputs.get("translations") or {}).values())
            relative_paths.extend([outputs[k] for k in ("transcript",) if outputs.get(k)])
            if not any(
                artifact_path(run_dir, p) == candidate_path.resolve() for p in relative_paths
            ):
                raise ValueError("Candidate is not a recorded output of the supplied run")
        identity = _identity(document, manifest)
        if mode == "translation-only":
            if source_path is None:
                raise ValueError("Translation-only evaluation needs its verified English --source")
            source = read_json(source_path)
            if prepared_binding is not None:
                # Evaluation-only projection after full lineage verification. Never
                # rewrite the frozen inference input or accept unchecked aliases.
                lineage = prepared_binding["english_lineage"]
                source = {
                    **source,
                    "reference_quality_tier": lineage["reference_quality_tier"],
                    "input_identity": lineage["input_identity"],
                }
            tier = source.get("reference_quality_tier")
            if (
                source.get("kind") != "transcript"
                or source.get("language") != "en"
                or source.get("input_provenance") != "manually_corrected"
                or tier not in {"human_reviewed_subtitle", "verified_verbatim"}
            ):
                raise ValueError(
                    "Translation-only requires explicitly human-reviewed English source text"
                )
            digest = sha256_file(source_path)
            if digest != document.get("source_transcript_sha256"):
                raise ValueError(
                    "Translation candidate does not identify the exact frozen English source"
                )
            report["source_sha256"] = digest
            report["source_reference_quality_tier"] = tier
            identity.update(source.get("input_identity") or {})
        elif mode == "end-to-end":
            if source_path is None:
                raise ValueError(
                    "End-to-end evaluation needs its ASR --source to verify audio lineage"
                )
            source = read_json(source_path)
            if source.get("kind") != "transcript" or source.get("input_provenance") not in {
                "asr_v1",
                "asr_experimental",
            }:
                raise ValueError(
                    "End-to-end source must be generated from audio, never a corrected reference"
                )
            if source.get("language") != "en" or sha256_file(source_path) != document.get(
                "source_transcript_sha256"
            ):
                raise ValueError("End-to-end source language/hash mismatch")
            identity = {**identity, **_identity(source, None)}
        _check_identity(reference, identity)
        report["input_identity_status"] = (
            "matched_declared_fields" if reference.get("input_identity") else "not_declared"
        )
        text, segments = _candidate_text(document)
        reference_text, refs = _reference_text(reference)
        excluded = _intervals(reference.get("unintelligible_intervals"))
        if excluded:
            if (
                not segments
                or not refs
                or reference_text != " ".join(s["text"] for s in refs)
                or text != " ".join(s["text"] for s in segments)
            ):
                raise ValueError(
                    "Unintelligible exclusions require complete native timing; no chunk timing is invented"
                )
            refs = [s for s in refs if not _overlaps(s, excluded)]
            segments = [s for s in segments if not _overlaps(s, excluded)]
            reference_text, text = (
                " ".join(s["text"] for s in refs),
                " ".join(s["text"] for s in segments),
            )
        if mode == "asr-only":
            if methodology == "dialogue-v1":
                from .dialogue_normalization import normalize_dialogue

                reference_audit = normalize_dialogue(
                    reference_text, segments=refs, cues=reference.get("cues"),
                    clip_duration_seconds=reference.get("clip_duration_seconds"),
                )
                hypothesis_audit = normalize_dialogue(
                    text, segments=segments,
                    clip_duration_seconds=(manifest or {}).get("processed_media_seconds"),
                )
            else:
                reference_audit, hypothesis_audit = (
                    _unchanged_text_audit(reference_text), _unchanged_text_audit(text)
                )
            report["normalization"] = {"reference": reference_audit, "hypothesis": hypothesis_audit}
            report["metrics"] = text_metrics(reference_audit["text"], hypothesis_audit["text"])
            report["score_label"] = (
                "verbatim_wer_cer"
                if report["reference_quality"]["verbatim"]
                else "approximate_subtitle_wer_cer"
            )
        else:
            report["metrics"] = translation_metrics(reference_text, text)
            report["score_label"] = "translation_lexical_similarity_not_accuracy"
        report["subtitle"] = subtitle_measures({**reference, "segments": refs}, segments)
        if methodology == "dialogue-v1":
            report["subtitle"]["text_scope"] = "Original timed segments; no acoustic times inferred by normalization"
        if not segments:
            report["subtitle"]["reason"] = (
                "Candidate has no target acoustic/cue timing; source unit spans are not used as target timing"
            )
        report["repetition"] = screen_output("", text)["measurements"]
        report["repetition"]["note"] = "Repetition can be intentional; inspect audio/reference"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report["issues"].append(str(exc))
    return report
