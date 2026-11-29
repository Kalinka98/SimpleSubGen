"""Explicit reference-free CPU analysis of frozen development ASR artifacts.

The preparation command reads batch job metadata, never its evaluation inputs.
Analysis consumes only the slim manifest and the pinned run manifests/transcripts.
It does not scan a dataset directory or follow any evaluator/reference lineage.
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from uuid import uuid4

from .artifacts import artifact_path, read_json, sha256_file, utc_now, write_json, write_text
from .asr_batch import DEFAULTS, _reserved_title, validate_binding, validate_plan

CONDITIONS = ("whisper-v1", "parakeet-control", "parakeet-silence-midpoint", "qwen-asr-control")
PRIORITY_SAMPLES = ("groundhog-day-01", "severance-01", "world-war-z-01")
_JOB_FIELDS = {
    "job_id",
    "sample_id",
    "title",
    "split",
    "condition",
    "inference",
    "configuration",
    "model",
}
_BINDING_FIELDS = {
    "status",
    "run_dir",
    "run_id",
    "manifest_sha256",
    "transcript_sha256",
    "actual_image_id",
    "actual_image_id_reason",
}
_INFERENCE_FIELDS = {
    "audio_path",
    "audio_sha256",
    "origin_path",
    "origin_sha256",
    "source_offset_seconds",
    "media_identity",
}
_MODEL_FIELDS = {
    "image",
    "image_id",
    "model_path",
    "identity",
    "identity_manifest_path",
    "identity_manifest_sha256",
}


def _digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def _new(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Choose a new immutable output: {path}")


def _development(job: dict) -> None:
    if job.get("split") != "development" or _reserved_title(job.get("title", "")):
        raise ValueError("Cross-model development analysis refuses holdout samples")
    if job.get("condition") not in CONDITIONS:
        raise ValueError("Unsupported analysis condition")


def prepare_inputs(plan_path: Path, state_path: Path, output: Path) -> dict:
    """Freeze a reference-free manifest; no reference/evaluation artifact is opened."""
    _new(output)
    plan_path, state_path = plan_path.resolve(strict=True), state_path.resolve(strict=True)
    plan, state = validate_plan(plan_path), read_json(state_path)
    plan_sha, state_sha = sha256_file(plan_path), sha256_file(state_path)
    if (
        state.get("kind") != "asr_batch_state"
        or state.get("plan_id") != plan["plan_id"]
        or state.get("plan_sha256") != plan_sha
    ):
        raise ValueError("State does not bind the exact frozen batch plan")
    records = []
    for source in plan["jobs"]:
        if source.get("condition") not in CONDITIONS:
            continue
        _development(source)
        binding = state["jobs"].get(source["job_id"], {})
        if binding.get("status") != "complete":
            raise ValueError(f"No completed binding for {source['job_id']}")
        job = {key: copy.deepcopy(source[key]) for key in _JOB_FIELDS}
        job["inference"] = {
            key: value for key, value in job["inference"].items() if key in _INFERENCE_FIELDS
        }
        job["model"] = {key: value for key, value in job["model"].items() if key in _MODEL_FIELDS}
        frozen_binding = {key: value for key, value in binding.items() if key in _BINDING_FIELDS}
        validate_binding(job, frozen_binding)
        records.append({"job": job, "binding": frozen_binding})
    payload = {
        "schema_version": 1,
        "kind": "cross_model_inputs",
        "conditions": list(CONDITIONS),
        "source_batch": {
            "plan_id": plan["plan_id"],
            "plan_sha256": plan_sha,
            "state_sha256": state_sha,
            "job_count": len(plan["jobs"]),
        },
        "records": sorted(
            records,
            key=lambda item: (item["job"]["sample_id"], CONDITIONS.index(item["job"]["condition"])),
        ),
    }
    payload["input_set_id"] = _digest(payload)
    validate_inputs(payload)
    if sha256_file(plan_path) != plan_sha or sha256_file(state_path) != state_sha:
        raise ValueError("Batch metadata changed during preparation")
    protected = [plan_path.parent, state_path.parent]
    protected += [Path(record["binding"]["run_dir"]).resolve() for record in records]
    if any(output.resolve().is_relative_to(path) for path in protected):
        raise ValueError("Keep analysis manifests outside historical batch/inference directories")
    write_json(output, payload)
    return payload


def validate_inputs(payload: dict) -> list[dict]:
    allowed = {"schema_version", "kind", "conditions", "source_batch", "records", "input_set_id"}
    if (
        set(payload) != allowed
        or payload.get("kind") != "cross_model_inputs"
        or payload.get("schema_version") != 1
    ):
        raise ValueError(
            "Analysis accepts only a versioned reference-free cross_model_inputs manifest"
        )
    if payload.get("input_set_id") != _digest(
        {k: v for k, v in payload.items() if k != "input_set_id"}
    ):
        raise ValueError("Analysis input-set identity changed")
    if payload["conditions"] != list(CONDITIONS):
        raise ValueError("Analysis requires the four explicit hypothesis conditions")
    batch = payload["source_batch"]
    if set(batch) != {"plan_id", "plan_sha256", "state_sha256", "job_count"}:
        raise ValueError("Source batch metadata cannot include evaluator inputs")
    records = payload["records"]
    if not isinstance(records, list) or not records:
        raise ValueError("No explicit hypothesis bindings")
    seen, grouped = set(), {}
    for record in records:
        if set(record) != {"job", "binding"}:
            raise ValueError("Only explicit job/binding records are accepted")
        job, binding = record["job"], record["binding"]
        if set(job) != _JOB_FIELDS or set(binding) - _BINDING_FIELDS:
            raise ValueError("Unknown analysis job/binding fields; keep references separate")
        if set(job["inference"]) - _INFERENCE_FIELDS:
            raise ValueError("Unknown inference identity fields")
        if (
            set(job["configuration"]) - (set(DEFAULTS) | {"backend"})
            or set(job["model"]) - _MODEL_FIELDS
        ):
            raise ValueError("Unknown configuration/model fields; keep evaluator inputs separate")
        if set(job["inference"]["media_identity"]) - {"sha256", "selected_stream_index"}:
            raise ValueError("Only frozen media hash and stream identity are accepted")
        if set(job["model"]["identity"]) - {
            "backend",
            "repository",
            "revision",
            "files",
            "asset_manifest_sha256",
        }:
            raise ValueError("Unknown model identity fields")
        _development(job)
        if binding.get("status") != "complete":
            raise ValueError("Analysis requires completed frozen runs")
        if job["job_id"] in seen:
            raise ValueError("Duplicate job ID")
        seen.add(job["job_id"])
        sample = grouped.setdefault(job["sample_id"], [])
        sample.append(job["condition"])
    if any(sorted(conditions) != sorted(CONDITIONS) for conditions in grouped.values()):
        raise ValueError("Each sample needs exactly one of each condition")
    return records


def _safe_id(value: str) -> str:
    if (
        not value
        or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."
            for c in value
        )
        or value in {".", ".."}
    ):
        raise ValueError("Sample/job IDs must be simple filename identifiers")
    return value


def _code_identity() -> dict:
    names = (
        "cross_model_reports.py",
        "cross_model_evidence.py",
        "cross_model_alignment.py",
        "asr_batch.py",
        "artifacts.py",
    )
    return {name: sha256_file(Path(__file__).parent / name) for name in names}


def _raw_phrase_matches(hypothesis: dict, phrase: list[str], bounds: dict | None) -> dict:
    """Locate literal lexical alternatives, with no claim that they are correct."""
    from .cross_model_evidence import comparison_key

    matches = []
    for unit in hypothesis["raw_units"]:
        if unit["kind"] not in {"chunk_text", "adjusted_segment"}:
            continue
        timing = unit["timing"]
        if (
            bounds
            and timing["start_seconds"] is not None
            and max(bounds["clip_start_seconds"], timing["start_seconds"])
            > min(bounds["clip_end_seconds"], timing["end_seconds"]) + 2.0
        ):
            continue
        words = list(re.finditer(r"[^\W_]+(?:['’][^\W_]+)*", unit["text"], re.UNICODE))
        keys = [comparison_key(word.group()) for word in words]
        for index in range(len(words) - len(phrase) + 1):
            if keys[index : index + len(phrase)] != phrase:
                continue
            span = [words[index].start(), words[index + len(phrase) - 1].end()]
            native = [
                word
                for word in hypothesis["raw_units"]
                if word["kind"] == "native_word"
                and word["chunk_index"] == unit["chunk_index"]
                and word["chunk_text_char_span"] is not None
                and word["chunk_text_char_span"][0] < span[1]
                and word["chunk_text_char_span"][1] > span[0]
            ]
            native_coverage = bool(native) and all(
                any(
                    word["chunk_text_char_span"][0] <= token.start()
                    and word["chunk_text_char_span"][1] >= token.end()
                    for word in native
                )
                for token in words[index : index + len(phrase)]
            )
            native_bounds = (
                {
                    "start_seconds": min(word["timing"]["start_seconds"] for word in native),
                    "end_seconds": max(word["timing"]["end_seconds"] for word in native),
                    "scope": "union_of_existing_native_estimates_not_new_word_alignment",
                }
                if native_coverage
                else None
            )
            if (
                bounds
                and native_bounds
                and max(bounds["clip_start_seconds"], native_bounds["start_seconds"])
                > min(bounds["clip_end_seconds"], native_bounds["end_seconds"]) + 2.0
            ):
                continue
            matches.append(
                {
                    "raw_unit_id": unit["unit_id"],
                    "json_pointer": unit["json_pointer"],
                    "char_span": span,
                    "text": unit["text"][span[0] : span[1]],
                    "timing": timing,
                    "chunk_index": unit["chunk_index"],
                    "matching_native_bounds": native_bounds,
                    "native_coverage_complete": native_coverage,
                    "native_records": [
                        {
                            "raw_unit_id": word["unit_id"],
                            "json_pointer": word["json_pointer"],
                            "selected": word["selected"],
                            "ownership_decision": word["ownership_decision"],
                            "timing": word["timing"],
                        }
                        for word in native
                    ],
                    "ownership_observation": "all_matching_native_records_rejected"
                    if native_coverage and all(word["selected"] is False for word in native)
                    else "matching_raw_text_retained_as_evidence_without_correctness_judgment",
                }
            )
    return {
        "exact_phrase_matches": matches[:8],
        "total_matches": len(matches),
        "truncated": len(matches) > 8,
        "observation": "exact_raw_alternatives_available"
        if matches
        else "no_exact_raw_phrase_match_in_compatible_saved_units",
        "limitations": "Exact lexical search only; coarse windows and repetition can yield multiple locations. Absence of a match does not prove a recognition omission.",
    }


def add_reconstruction_traces(pair: dict, left: dict, right: dict) -> None:
    """Annotate correspondence with raw alternatives; never change alignment edges."""
    from .cross_model_evidence import comparison_key

    pair["raw_alternative_search"] = {
        "version": "native-bounds-v1",
        "maximum_exported_locations": 8,
        "time_tolerance_seconds": 2.0,
        "timing_policy": "Complete matching native coverage constrains search by its existing word estimates; otherwise original coarse unit bounds remain uncertain",
    }
    for region in pair["regions"]:
        if region["relation"] == "exact_lexical_agreement":
            continue
        trace = {}
        for side_name, hypothesis, opposite, other_hypothesis in (
            ("left", left, "right", right),
            ("right", right, "left", left),
        ):
            side = region[side_name]
            other_range = region[opposite]["token_range"]
            phrase = [
                comparison_key(token["text"])
                for token in other_hypothesis["canonical_tokens"][slice(*other_range)]
            ]
            sources = [
                source
                for item in side["evidence"]
                for source in item["sources"]
                if source.get("layer") == "raw_recognition"
            ]
            trace[side_name] = {
                "canonical_raw_sources": sources,
                "canonical_mapping_complete": hypothesis["reconstruction"][
                    "canonical_mapping_complete"
                ],
                "other_hypothesis_phrase_in_this_raw_evidence": _raw_phrase_matches(
                    hypothesis, phrase, region["audio_seek_interval"]
                )
                if phrase
                else None,
                "interpretation": "Raw alternatives and ownership decisions localize evidence layers; no acoustic error or reconstruction failure is inferred.",
            }
        region["within_model_evidence"] = trace


def _markdown(report: dict) -> str:
    lines = [
        "# Reference-independent cross-model correspondence",
        "",
        "Pairwise correspondence is evidence about hypotheses, not transcription accuracy. No winner, vote, corrected transcript or WER is produced.",
        "",
        f"Input set: `{report['input_set_id']}`. Samples: {len(report['samples'])}.",
        "",
        "| Sample | Status | Hypotheses | Pairs | CPU seconds | Wall seconds |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for scene in report["samples"]:
        lines.append(
            f"| {scene['sample_id']} | {scene['status']} | {len(scene['hypotheses'])} | {len(scene['pairs'])} | {scene['cpu_analysis_seconds']:.4f} | {scene['wall_analysis_seconds']:.4f} |"
        )
    lines += [
        "",
        "## Pairwise relationship counts",
        "",
        "Counts describe display correspondences and gaps, never error rates or model quality.",
        "",
        "| Sample | Pair | Correlated | Relationships |",
        "| --- | --- | --- | --- |",
    ]
    for scene in report["samples"]:
        for pair in scene["pairs"]:
            lines.append(
                f"| {scene['sample_id']} | {pair['label']} | {pair['correlated_hypotheses']} | {pair['relation_counts']} |"
            )
    lines += ["", "## Explicit evidence exports", ""]
    for scene in report["samples"]:
        for item in scene["hypotheses"] + scene["pairs"]:
            lines.append(f"- [{scene['sample_id']} / {item['label']}]({item['path']})")
        lines += [f"- {issue}" for issue in scene["issues"]]
    lines += ["", "## Limitations", ""] + [f"- {value}" for value in report["limitations"]]
    return "\n".join(lines) + "\n"


def analyze_inputs(
    inputs_path: Path, output_root: Path, sample_ids: list[str] | None = None
) -> Path:
    """Read only explicit pinned hypothesis artifacts and export a unique CPU report."""
    from .cross_model_alignment import align_pair
    from .cross_model_evidence import build_hypothesis

    inputs_path = inputs_path.resolve(strict=True)
    payload = read_json(inputs_path)
    records = validate_inputs(payload)
    inputs_sha = sha256_file(inputs_path)
    samples = {record["job"]["sample_id"] for record in records}
    if sample_ids:
        if len(set(sample_ids)) != len(sample_ids) or set(sample_ids) - samples:
            raise ValueError("Select unique sample IDs present in the frozen input set")
        samples = set(sample_ids)
    order = sorted(
        samples,
        key=lambda sample: (
            PRIORITY_SAMPLES.index(sample) if sample in PRIORITY_SAMPLES else len(PRIORITY_SAMPLES),
            sample,
        ),
    )
    for sample in order:
        _safe_id(sample)
    output_root = output_root.resolve()
    if any(
        output_root.is_relative_to(Path(record["binding"]["run_dir"]).resolve())
        for record in records
    ):
        raise ValueError("Keep analysis outputs outside historical inference runs")
    identifier = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    destination = output_root / "analyses" / identifier
    destination.mkdir(parents=True, exist_ok=False)
    code = _code_identity()
    accessed = {str(inputs_path): inputs_sha}
    scenes = []
    for sample_id in order:
        started = time.perf_counter()
        started_cpu = time.process_time()
        scene = {
            "sample_id": sample_id,
            "status": "complete",
            "hypotheses": [],
            "pairs": [],
            "issues": [],
        }
        scenes.append(scene)
        hypotheses = []
        try:
            for condition in CONDITIONS:
                record = next(
                    item
                    for item in records
                    if item["job"]["sample_id"] == sample_id
                    and item["job"]["condition"] == condition
                )
                job, binding = record["job"], record["binding"]
                run = Path(binding["run_dir"]).resolve(strict=True)
                manifest = validate_binding(job, binding)
                candidate = artifact_path(run, manifest["artifacts"]["transcript"])
                accessed[str(run / "manifest.json")] = binding["manifest_sha256"]
                accessed[str(candidate)] = binding["transcript_sha256"]
                hypothesis = build_hypothesis(read_json(candidate), manifest, job, binding)
                hypotheses.append(hypothesis)
                path = destination / "samples" / sample_id / f"{condition}.evidence.json"
                write_json(path, hypothesis)
                scene["hypotheses"].append(
                    {
                        "label": condition,
                        "path": str(path.relative_to(destination)),
                        "sha256": sha256_file(path),
                        "canonical_tokens": len(hypothesis["canonical_tokens"]),
                        "raw_units": len(hypothesis["raw_units"]),
                        "canonical_mapping_complete": hypothesis["reconstruction"][
                            "canonical_mapping_complete"
                        ],
                        "rejected_native_words": hypothesis["reconstruction"][
                            "rejected_native_word_count"
                        ],
                        "timing_kinds": dict(
                            Counter(
                                token["timing"]["kind"] for token in hypothesis["canonical_tokens"]
                            )
                        ),
                    }
                )
            for left, right in combinations(hypotheses, 2):
                pair = align_pair(left, right)
                add_reconstruction_traces(pair, left, right)
                label = left["condition"] + "--" + right["condition"]
                path = destination / "samples" / sample_id / f"{label}.alignment.json"
                write_json(path, pair)
                scene["pairs"].append(
                    {
                        "label": label,
                        "path": str(path.relative_to(destination)),
                        "sha256": sha256_file(path),
                        "summary": pair.get("summary"),
                        "status": pair.get("status"),
                        "correlated_hypotheses": pair["correlated_hypotheses"],
                        "relation_counts": pair["relation_counts"],
                    }
                )
                if pair["status"] != "complete":
                    scene["status"] = "bounded_unresolved"
        except (OSError, ValueError, TypeError, KeyError) as exc:
            scene.update(status="analysis_failed", issues=[str(exc)])
        scene["cpu_analysis_seconds"] = time.process_time() - started_cpu
        scene["wall_analysis_seconds"] = time.perf_counter() - started
    changed = [path for path, digest in accessed.items() if sha256_file(Path(path)) != digest]
    if changed or _code_identity() != code:
        raise ValueError("Frozen input or analysis code changed during analysis")
    report = {
        "schema_version": 1,
        "kind": "cross_model_analysis",
        "created_at": utc_now(),
        "input_set_id": payload["input_set_id"],
        "inputs": {"path": str(inputs_path), "sha256": inputs_sha},
        "source_batch": payload["source_batch"],
        "implementation_sha256": code,
        "runtime_identity": {
            "python": sys.version,
            "platform": platform.platform(),
            "unicode_version": unicodedata.unidata_version,
        },
        "samples": scenes,
        "summary": {
            "samples": len(scenes),
            "statuses": dict(Counter(scene["status"] for scene in scenes)),
            "hypotheses": sum(len(scene["hypotheses"]) for scene in scenes),
            "pairs": sum(len(scene["pairs"]) for scene in scenes),
        },
        "accessed_input_files": accessed,
        "reference_isolation": {
            "reference_inputs": [],
            "reference_files_opened": False,
            "source_plan_followed_during_analysis": False,
            "audio_or_models_loaded": False,
            "directory_discovery": False,
        },
        "limitations": [
            "Lexical agreement is correspondence evidence and never establishes correctness.",
            "Both Parakeet conditions share a model family and are correlated; no voting is performed.",
            "Whisper adjusted segment times and Qwen chunk windows are uncertain bounds, not native word timestamps.",
            "Pairwise monotonic alignments do not create a four-model consensus or resolve overlapping speakers.",
            "Gaps are relative to another hypothesis; they do not prove omitted or hallucinated speech.",
            "Raw/ownership traces localize reconstruction differences without proving an acoustic error.",
            "Bounded ambiguous or unsupported relationships remain unresolved; no corrected transcript is emitted.",
        ],
    }
    write_json(destination / "report.json", report)
    write_text(destination / "report.md", _markdown(report))
    write_json(
        destination / "manifest.json",
        {
            "schema_version": 1,
            "kind": "cross_model_analysis_manifest",
            "status": "complete"
            if all(scene["status"] == "complete" for scene in scenes)
            else "incomplete",
            "report_sha256": sha256_file(destination / "report.json"),
            "markdown_sha256": sha256_file(destination / "report.md"),
            "implementation_sha256": code,
        },
    )
    return destination
