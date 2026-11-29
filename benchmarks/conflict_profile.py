"""CPU-only conflict equivalence and synthetic scaling measurements.

The historical quadratic oracle lives in this diagnostic command, never in
inference. The command reads only the supplied plan/state and ASR transcripts;
it does not open evaluation references, media, model files, or holdout artifacts.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from .artifacts import read_json, sha256_file, utc_now, write_json, write_text
from .reconciliation import _conflict_pairs, _conflicts, _normalized, reconstruct_transcript


def historical_conflicts(records, decisions, chunks):
    """Frozen pre-optimization implementation, used only for equivalence/profile."""
    windows = {
        chunk["index"]: (
            chunk["offset_seconds"],
            chunk["offset_seconds"] + chunk["duration_seconds"],
        )
        for chunk in chunks
    }
    conflicts = []
    for index, record in enumerate(records):
        for other_index in range(index):
            other = records[other_index]
            if record["chunk_index"] == other["chunk_index"]:
                continue
            a, b = windows[record["chunk_index"]], windows[other["chunk_index"]]
            if min(a[1], b[1]) <= max(a[0], b[0]):
                continue
            start = max(record["start"], other["start"], a[0], b[0])
            end = min(record["end"], other["end"], a[1], b[1])
            point = record["start"] == record["end"] or other["start"] == other["end"]
            if end < start or (end == start and not point):
                continue
            if _normalized(record["text"]) == _normalized(other["text"]):
                continue
            conflicts.append(
                {
                    "record_indices": [other_index, index],
                    "texts": [other["text"], record["text"]],
                    "selected": [decisions[other_index]["selected"], decisions[index]["selected"]],
                    "resolution": "ownership_only_no_semantic_judgment",
                }
            )
    return conflicts


def synthetic_case(record_count: int):
    """Speech-density fixture: 75 native records/30s, 5s chunk overlaps."""
    chunks, records = [], []
    for chunk_index in range(math.ceil(record_count / 75)):
        offset = chunk_index * 25.0
        chunks.append({"index": chunk_index, "offset_seconds": offset, "duration_seconds": 30.0})
        for native_index in range(min(75, record_count - len(records))):
            start = offset + native_index * 0.4
            records.append(
                {
                    "chunk_index": chunk_index,
                    "start": start,
                    "end": start + 0.3,
                    "text": f"word-{chunk_index}-{native_index}",
                }
            )
    decisions = [{"selected": index % 7 != 0} for index in range(record_count)]
    return records, decisions, chunks


def _measure(function, records, decisions, chunks, repeats):
    wall, cpu, result = [], [], None
    for _ in range(repeats):
        before_wall, before_cpu = time.perf_counter(), time.process_time()
        result = function(records, decisions, chunks)
        cpu.append(time.process_time() - before_cpu)
        wall.append(time.perf_counter() - before_wall)
    return result, {
        "repeats": repeats,
        "wall_seconds": wall,
        "cpu_seconds": cpu,
        "median_wall_seconds": statistics.median(wall),
        "median_cpu_seconds": statistics.median(cpu),
    }


def profile_synthetic():
    rows = []
    for size in (300, 1000, 3000, 10800, 32400):
        records, decisions, chunks = synthetic_case(size)
        optimized, optimized_time = _measure(_conflicts, records, decisions, chunks, 3)
        historical_time, equivalent = None, None
        if size <= 3000:
            historical, historical_time = _measure(historical_conflicts, records, decisions, chunks, 1)
            equivalent = optimized == historical
            if not equivalent:
                raise AssertionError("Synthetic conflict semantics changed")
        rows.append(
            {
                "record_count": size,
                "chunk_count": len(chunks),
                "audio_duration_seconds": chunks[-1]["offset_seconds"] + 30,
                "historical_all_preceding_pairs": size * (size - 1) // 2,
                "temporally_compatible_native_pairs": sum(1 for _ in _conflict_pairs(records, chunks)),
                "conflicts": len(optimized),
                "optimized": optimized_time,
                "historical": historical_time,
                "exact_output_equivalence": equivalent,
                "historical_omission_reason": None if historical_time else "Bound CPU work: quadratic oracle measured only through 3000 records.",
            }
        )
    return rows


def saved_equivalence(plan_path: Path, state_path: Path):
    plan_sha, state_sha = sha256_file(plan_path), sha256_file(state_path)
    plan, state = read_json(plan_path), read_json(state_path)
    if state.get("plan_id") != plan.get("plan_id") or state.get("plan_sha256") != plan_sha:
        raise ValueError("State must bind the exact supplied plan")
    rows = []
    for job in plan["jobs"]:
        if job.get("split") != "development":
            continue
        if job.get("configuration", {}).get("backend") != "parakeet":
            continue
        title = "".join(character for character in job["title"].casefold() if character.isalnum())
        if "blackmirror" in title or "rickandmorty" in title:
            raise ValueError("Holdout artifacts are forbidden")
        binding = state["jobs"][job["job_id"]]
        if binding.get("status") != "complete":
            raise ValueError("Saved equivalence requires completed jobs")
        candidate_path = Path(binding["run_dir"]) / "transcript.json"
        digest = sha256_file(candidate_path)
        if digest != binding["transcript_sha256"]:
            raise ValueError("Candidate SHA256 differs from frozen state")
        transcript = read_json(candidate_path)
        if transcript.get("input_provenance") not in {"asr_v1", "asr_experimental"}:
            raise ValueError("Only original media-derived ASR hypotheses are accepted")
        started = time.perf_counter()
        optimized = reconstruct_transcript(transcript, "midpoint-ownership")
        optimized_seconds = time.perf_counter() - started
        with patch("benchmarks.reconciliation._conflicts", historical_conflicts):
            started = time.perf_counter()
            historical = reconstruct_transcript(transcript, "midpoint-ownership")
            historical_seconds = time.perf_counter() - started
        if optimized != historical:
            raise AssertionError(f"Reconstruction semantics changed for {job['job_id']}")
        diagnostic = optimized["native_evidence"]["overlap_reconciliation"]
        original = transcript.get("native_evidence", {}).get("overlap_reconciliation", {})
        saved_disagreements_match = None
        if original.get("strategy") == "midpoint-ownership":
            saved_disagreements_match = diagnostic["disagreements"] == original["disagreements"]
            if not saved_disagreements_match:
                raise AssertionError("Optimized conflicts differ from saved midpoint diagnostics")
        if sha256_file(candidate_path) != digest:
            raise ValueError("Candidate changed during conflict equivalence audit")
        rows.append(
            {
                "sample_id": job["sample_id"],
                "condition": job["condition"],
                "job_id": job["job_id"],
                "candidate": {"path": str(candidate_path), "sha256": digest},
                "native_record_count": diagnostic["original_record_count"],
                "conflicts": len(diagnostic["disagreements"]),
                "exact_reconstruction_equivalence": True,
                "saved_midpoint_disagreements_match": saved_disagreements_match,
                "optimized_reconstruction_wall_seconds": optimized_seconds,
                "historical_reconstruction_wall_seconds": historical_seconds,
            }
        )
    if sha256_file(plan_path) != plan_sha or sha256_file(state_path) != state_sha:
        raise ValueError("Plan or state changed during equivalence audit")
    return rows


def run_profile(plan_path: Path, state_path: Path, output_root: Path) -> Path:
    output = output_root / ("conflicts-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12])
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "kind": "conflict_equivalence_profile",
        "created_at": utc_now(),
        "runtime": {"python": sys.version, "platform": platform.platform(), "logical_cpu_count": os.cpu_count()},
        "plan": {"path": str(plan_path.resolve()), "sha256": sha256_file(plan_path)},
        "state": {"path": str(state_path.resolve()), "sha256": sha256_file(state_path)},
        "implementation_sha256": sha256_file(Path(__file__).with_name("reconciliation.py")),
        "profile_sha256": sha256_file(__file__),
        "limits": [
            "Synthetic results measure interval indexing, not model inference or transcript correctness.",
            "Ordinary speech-density windows are used; mutually overlapping dense windows can still require quadratic output.",
            "No reference, media, model, corrected transcript, or holdout artifact is opened.",
            "Old and optimized implementations use identical conflict semantics and midpoint ownership.",
        ],
        "synthetic": profile_synthetic(),
        "saved_development_artifacts": saved_equivalence(plan_path, state_path),
    }
    write_json(output / "report.json", report)
    lines = ["# Conflict indexing equivalence and CPU profile", "", "All saved-artifact comparisons use only original ASR hypotheses.", "", "| Native records | Chunk windows | Temporal pairs | Old CPU seconds | New CPU seconds |", "| ---: | ---: | ---: | ---: | ---: |"]
    for row in report["synthetic"]:
        old = row["historical"]
        old_text = f"{old['median_cpu_seconds']:.6f}" if old else "not run (bounded)"
        lines.append(f"| {row['record_count']} | {row['chunk_count']} | {row['temporally_compatible_native_pairs']} | {old_text} | {row['optimized']['median_cpu_seconds']:.6f} |")
    rows = report["saved_development_artifacts"]
    lines.extend(["", f"Exact full midpoint reconstruction equivalence: {len(rows)}/{len(rows)} saved Parakeet development artifacts.", f"Exact saved midpoint disagreement equivalence: {sum(row['saved_midpoint_disagreements_match'] is True for row in rows)} artifacts.", "", *report["limits"], ""])
    write_text(output / "report.md", "\n".join(lines))
    return output / "report.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    print(run_profile(args.plan, args.state, args.output_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
