"""Inference-free text, timing, coverage and SRT diagnostics.

Normalized scores use NFC, casefolding, punctuation-to-space and collapsed whitespace.
Raw WER uses whitespace tokens; raw CER includes whitespace. Scores are not MT judges.
"""

from __future__ import annotations

import difflib
import json
import math
import re
import statistics
import unicodedata
from pathlib import Path

from .artifacts import artifact_path, read_json, sha256_file, validate_segments


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(
        " " if unicodedata.category(char).startswith("P") else char for char in text
    ).split())


def _edit_counts(reference: list, hypothesis: list) -> tuple[int, int, int]:
    """Exact Levenshtein counts, using a widened band and linear-row storage."""
    prefix = 0
    while prefix < min(len(reference), len(hypothesis)):
        if reference[prefix] != hypothesis[prefix]:
            break
        prefix += 1
    reference, hypothesis = reference[prefix:], hypothesis[prefix:]
    suffix = 0
    while suffix < min(len(reference), len(hypothesis)):
        if reference[-1 - suffix] != hypothesis[-1 - suffix]:
            break
        suffix += 1
    if suffix:
        reference, hypothesis = reference[:-suffix], hypothesis[:-suffix]
    n, m = len(reference), len(hypothesis)
    if not n:
        return 0, 0, m
    if not m:
        return 0, n, 0
    band = max(abs(n - m), 8)
    while True:
        # Distance, substitutions, deletions, insertions; substitution wins tied paths.
        previous = {j: (j, 0, 0, j) for j in range(min(m, band) + 1)}
        for i in range(1, n + 1):
            current = {0: (i, 0, i, 0)} if i <= band else {}
            for j in range(max(1, i - band), min(m, i + band) + 1):
                choices = []
                if j - 1 in previous:
                    distance, s, d, inserted = previous[j - 1]
                    mismatch = int(reference[i - 1] != hypothesis[j - 1])
                    choices.append((distance + mismatch, s + mismatch, d, inserted))
                if j in previous:
                    distance, s, d, inserted = previous[j]
                    choices.append((distance + 1, s, d + 1, inserted))
                if j - 1 in current:
                    distance, s, d, inserted = current[j - 1]
                    choices.append((distance + 1, s, d, inserted + 1))
                if choices:
                    current[j] = min(choices, key=lambda value: value[0])
            previous = current
        result = previous.get(m)
        if result is not None and result[0] <= band:
            return result[1:]
        band = min(max(n, m), band * 2)


def _metric(reference: list, hypothesis: list) -> dict:
    substitutions, deletions, insertions = _edit_counts(reference, hypothesis)
    return {
        "rate": (substitutions + deletions + insertions) / len(reference) if reference else None,
        "reference_units": len(reference), "hypothesis_units": len(hypothesis),
        "substitutions": substitutions, "deletions": deletions, "insertions": insertions,
        "reason": None if reference else "No reference units; rate is undefined",
    }


def text_metrics(reference: str, hypothesis: str) -> dict:
    normalized_reference, normalized_hypothesis = normalize(reference), normalize(hypothesis)
    return {
        "wer": {"raw": _metric(reference.split(), hypothesis.split()),
                "normalized": _metric(normalized_reference.split(), normalized_hypothesis.split())},
        "cer": {"raw": _metric(list(reference), list(hypothesis)),
                "normalized": _metric(list(normalized_reference), list(normalized_hypothesis))},
    }


def _intervals(values: list | None) -> list[tuple[float, float]]:
    result = []
    for value in values or []:
        start, end = (value["start"], value["end"]) if isinstance(value, dict) else value
        start, end = float(start), float(end)
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError("Annotation intervals need finite, nonnegative, increasing times")
        result.append((start, end))
    merged = []
    for start, end in sorted(result):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _overlaps(segment: dict, intervals: list) -> bool:
    return any(segment["start"] < end and segment["end"] > start for start, end in intervals)


def _timing(reference: list[dict], hypothesis: list[dict]) -> dict:
    ref = [(s, normalize(s["text"])) for s in reference if normalize(s["text"])]
    hyp = [(s, normalize(s["text"])) for s in hypothesis if normalize(s["text"])]
    matcher = difflib.SequenceMatcher(
        None, [text for _, text in ref], [text for _, text in hyp], autojunk=False
    )
    errors = {"onset": [], "offset": []}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            r, h = ref[block.a + offset][0], hyp[block.b + offset][0]
            errors["onset"].append(abs(r["start"] - h["start"]) * 1000)
            errors["offset"].append(abs(r["end"] - h["end"]) * 1000)
    return {
        "method": "Monotonic exact normalized segment-text matches only; unmatched text unscored",
        "matched_segments": len(errors["onset"]),
        **{name: {"median_ms": statistics.median(values) if values else None,
                  "p95_ms": sorted(values)[math.ceil(len(values) * .95) - 1] if values else None}
           for name, values in errors.items()},
    }


def _coverage(reference: dict, hypothesis: list[dict]) -> dict:
    excluded = _intervals(reference.get("unintelligible_intervals"))

    def subtract(intervals):
        remaining = intervals
        for left, right in excluded:
            updated = []
            for start, end in remaining:
                if end <= left or start >= right:
                    updated.append((start, end))
                else:
                    if start < left:
                        updated.append((start, left))
                    if end > right:
                        updated.append((right, end))
            remaining = updated
        return remaining

    speech = subtract(_intervals(reference.get("speech_intervals")))
    silence = subtract(_intervals(reference.get("silence_intervals")))
    predicted = _intervals([
        (s["start"], s["end"]) for s in hypothesis
        if s["text"].strip() and s["start"] >= 0 and s["end"] > s["start"]
    ])
    total = sum(end - start for start, end in speech)
    covered = sum(max(0, min(end, he) - max(start, hs))
                  for start, end in speech for hs, he in predicted)
    return {
        "method": "Approximate cue-span overlap with annotations; not acoustic proof",
        "annotated_speech_seconds": total if speech else None,
        "covered_speech_fraction": covered / total if total else None,
        "missed_speech_seconds": max(0, total - covered) if total else None,
        "hypothesis_segments_overlapping_annotated_silence": sum(
            bool(s["text"].strip()) and _overlaps(s, silence) for s in hypothesis
        ) if silence else None,
        "reason": None if speech else "No speech annotations",
    }


def _seconds(value: str) -> float:
    match = re.fullmatch(r"(-?\d+):([0-5]\d):([0-5]\d),(\d{3})", value.strip())
    if not match:
        raise ValueError("Invalid SRT timestamp")
    hours, minutes, seconds, milliseconds = map(int, match.groups())
    total = abs(hours) * 3600 + minutes * 60 + seconds + milliseconds / 1000
    return -total if value.strip().startswith("-") else total


def subtitle_diagnostics(path: Path) -> dict:
    counts = dict.fromkeys((
        "invalid_timestamp", "negative_timestamp", "nonpositive_duration", "out_of_order",
        "overlap", "too_many_lines", "long_line", "cps_above_target", "cps_warning",
        "invalid_sequence", "empty_document", "empty_text",
    ), 0)
    content = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
    blocks = [b for b in re.split(r"\n\s*\n", content) if b.strip()]
    findings, previous_start, furthest_end = [], None, None
    if not blocks:
        counts["empty_document"] = 1
    for number, block in enumerate(blocks, 1):
        lines, issues, cps = block.splitlines(), [], None
        if lines[0].strip() != str(number):
            issues.append("invalid_sequence")
        try:
            left, right = lines[1].split("-->")
            start, end = _seconds(left), _seconds(right)
            if start < 0 or end < 0:
                issues.append("negative_timestamp")
            if end <= start:
                issues.append("nonpositive_duration")
            if previous_start is not None and start < previous_start:
                issues.append("out_of_order")
            if furthest_end is not None and start < furthest_end:
                issues.append("overlap")
            previous_start = start
            furthest_end = max(furthest_end if furthest_end is not None else end, end)
            text = [re.sub(r"<[^>]*>", "", line) for line in lines[2:]]
            if not any(line.strip() for line in text):
                issues.append("empty_text")
            if len(text) > 2:
                issues.append("too_many_lines")
            if any(len(line) > 42 for line in text):
                issues.append("long_line")
            if end > start:
                cps = sum(map(len, text)) / (end - start)
                if cps > 17:
                    issues.append("cps_above_target")
                if cps > 20:
                    issues.append("cps_warning")
        except (ValueError, IndexError):
            issues.append("invalid_timestamp")
        for issue in issues:
            counts[issue] += 1
        if issues:
            findings.append({"cue": number, "issues": issues, "characters_per_second": cps})
    return {"cue_count": len(blocks), "counts": counts, "findings": findings}


def evaluate_run(run_dir: Path, reference_path: Path | None = None) -> dict:
    run_dir = run_dir.resolve()
    report = {
        "schema_version": 1, "kind": "evaluation", "run_directory": str(run_dir),
        "reference_path": str(reference_path.resolve()) if reference_path else None,
        "outputs": {}, "subtitle_diagnostics": {}, "issues": [],
        "limitations": [
            "Text scores do not establish translation faithfulness or naturalness.",
            "Timing scores exclude unmatched text; annotation coverage is a screening signal.",
            "Reference edition and timeline must be verified by the evaluator.",
        ],
    }
    try:
        manifest = read_json(run_dir / "manifest.json")
    except (OSError, ValueError) as exc:
        return {**report, "status": "unreadable", "error": str(exc)}
    for key in ("run_id", "mode", "status", "input", "configuration", "models",
                "timings_seconds", "resources", "active_rtf", "processed_media_seconds", "error"):
        report[key] = manifest.get(key)
    reference = None
    if reference_path:
        try:
            reference = read_json(reference_path)
            reference["segments"] = validate_segments(reference.get("segments"))
            report["reference_sha256"] = sha256_file(reference_path)
        except (OSError, ValueError) as exc:
            report["issues"].append(f"Reference unavailable: {exc}")
            reference = None
    artifacts = manifest.get("artifacts") or {}
    documents = {"transcript": artifacts["transcript"]} if artifacts.get("transcript") else {}
    documents.update({f"translation:{lang}": path
                      for lang, path in (artifacts.get("translations") or {}).items()})
    for name, relative in documents.items():
        try:
            path = artifact_path(run_dir, relative)
            document = read_json(path)
            segments = validate_segments(document.get("segments"))
            output = {
                "language": document.get("language"), "segment_count": len(segments),
                "artifact_sha256": sha256_file(path),
                "source_transcript_sha256": document.get("source_transcript_sha256"),
                "input_provenance": document.get("input_provenance"),
                "method": document.get("method"),
                "metrics": None, "timing": None, "coverage": None,
                "reason": "No matching-language reference supplied",
            }
            selected = reference
            if reference and name.startswith("translation:"):
                selected = (reference.get("translations") or {}).get(document.get("language"),
                                                                      reference)
            if selected and selected.get("language") == document.get("language"):
                from .reference_evaluation import reference_quality

                output["reference_quality"] = reference_quality(selected)
                output["score_label"] = ("translation_lexical_distance_not_asr_accuracy"
                    if name.startswith("translation:") else "verbatim_wer_cer"
                    if output["reference_quality"]["verbatim"] else "approximate_subtitle_wer_cer")
                refs = validate_segments(selected.get("segments"))
                excluded = _intervals(selected.get("unintelligible_intervals"))
                ref_scored = [s for s in refs if not _overlaps(s, excluded)]
                hyp_scored = [s for s in segments if not _overlaps(s, excluded)]
                output.update(
                    metrics=text_metrics(" ".join(s["text"] for s in ref_scored),
                                         " ".join(s["text"] for s in hyp_scored)),
                    timing=_timing(ref_scored, hyp_scored), coverage=_coverage(selected, hyp_scored),
                    reason=None,
                    excluded_unintelligible_segments={
                        "reference": len(refs) - len(ref_scored),
                        "hypothesis": len(segments) - len(hyp_scored),
                        "method": "Conservatively exclude whole overlapping segments",
                    },
                    empty_reference_hypothesis_segments=sum(bool(s["text"].strip())
                        for s in hyp_scored) if not any(s["text"].strip() for s in ref_scored) else None,
                )
            report["outputs"][name] = output
        except (OSError, ValueError, TypeError, KeyError) as exc:
            report["issues"].append(f"{name}: {exc}")
    for lang, relative in (artifacts.get("subtitles") or {}).items():
        try:
            report["subtitle_diagnostics"][lang] = subtitle_diagnostics(artifact_path(run_dir, relative))
        except (OSError, ValueError, TypeError) as exc:
            report["subtitle_diagnostics"][lang] = {"error": str(exc)}
    return report


def compare_runs(run_dirs: list[Path]) -> dict:
    groups, rejected = {}, []
    for run_dir in map(Path, run_dirs):
        reference_path = None
        try:
            saved = read_json(run_dir / "evaluation.json")
            if saved.get("kind") == "evaluation" and saved.get("reference_path"):
                reference_path = Path(saved["reference_path"])
        except (OSError, ValueError):
            pass
        report = evaluate_run(run_dir, reference_path)
        source = report.get("input") or {}
        if report.get("mode") == "translate":
            hashes = {item["source_transcript_sha256"] for name, item in report["outputs"].items()
                      if name.startswith("translation:") and item.get("source_transcript_sha256")}
            identity = {"kind": "translation", "source_transcript_sha256": next(iter(hashes), None)}
            valid = len(hashes) == 1
        else:
            identity = {"kind": "media", **{key: source.get(key) for key in (
                "sha256", "selected_stream_index", "clip_start_seconds", "clip_duration_seconds"
            )}}
            valid = bool(identity["sha256"]) and (
                report.get("mode") == "transcribe" or identity["selected_stream_index"] is not None
            )
        if not valid:
            rejected.append({"run": report, "reason": "Missing or ambiguous comparison identity"})
        else:
            key = json.dumps(identity, sort_keys=True)
            groups.setdefault(key, {"identity": identity, "runs": []})["runs"].append(report)
    for group in groups.values():
        hashes = {run.get("reference_sha256") for run in group["runs"]}
        scored = [{name for name, output in run["outputs"].items() if output.get("metrics")}
                  for run in group["runs"]]
        common = set.intersection(*scored) if scored else set()
        group["quality_comparable"] = len(hashes) == 1 and None not in hashes and bool(common)
        group["common_scored_outputs"] = sorted(common)
        group["quality_comparison_reason"] = None if group["quality_comparable"] else (
            "Matching inputs do not establish matching references; quality scores unavailable "
            "or reference fingerprints differ"
        )
    return {
        "schema_version": 1, "kind": "comparison", "compatible": len(groups) == 1 and not rejected,
        "groups": list(groups.values()), "incompatible_runs": rejected,
        "limitations": [
            "Different input groups are incompatible and are not ranked.",
            "Compare common output languages only; translation requires identical transcript hashes.",
            "Missing metrics stay unavailable; no automatic translation faithfulness score.",
        ],
    }


def render_report(report: dict) -> str:
    def safe(value):
        return str(value).replace("|", r"\|").replace("\n", " ")

    def rate(output, metric):
        value = ((output.get("metrics") or {}).get(metric) or {}).get("normalized", {})
        return f"{value['rate']:.2%}" if value.get("rate") is not None else "unavailable"

    if report.get("kind") == "comparison":
        lines = ["# Benchmark comparison", "", f"Compatible inputs: {report['compatible']}", ""]
        for number, group in enumerate(report["groups"], 1):
            lines.extend([f"## Input group {number}", "", f"`{json.dumps(group['identity'])}`", ""])
            lines.extend([f"Comparable reference scores: {group['quality_comparable']}", ""])
            lines.extend(render_report(run) for run in group["runs"])
        for item in report["incompatible_runs"]:
            lines.extend(["## Uncomparable run", "", item["reason"], "", render_report(item["run"])])
    else:
        lines = [f"## Run {safe(report.get('run_id') or report.get('run_directory'))}", "",
                 f"Mode: {safe(report.get('mode'))}; status: {safe(report.get('status'))}", "",
                 "| Output | Language | Normalized WER | Normalized CER |",
                 "| --- | --- | --- | --- |"]
        for name, output in report.get("outputs", {}).items():
            lines.append(f"| {safe(name)} | {safe(output.get('language'))} | "
                         f"{rate(output, 'wer')} | {rate(output, 'cer')} |")
        for name, output in report.get("outputs", {}).items():
            if output.get("score_label"):
                lines.extend(["", f"{safe(name)} score interpretation: {safe(output['score_label'])}"])
            if output.get("reason"):
                lines.extend(["", f"{safe(name)}: {safe(output['reason'])}"])
        lines.extend(["", "Measurements:", "", "```json", json.dumps({key: report.get(key) for key
                     in ("timings_seconds", "resources", "active_rtf", "subtitle_diagnostics")},
                     ensure_ascii=False, indent=2), "```", ""])
        if report.get("error"):
            lines.extend([f"Run error: {safe(report['error'])}", ""])
        lines.extend(f"- {safe(issue)}" for issue in report.get("issues", []))
    lines.extend(["", *[f"- {item}" for item in report.get("limitations", [])], ""])
    return "\n".join(lines)
