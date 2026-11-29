"""Reference-free reconstruction of a single ASR model's native chunk evidence.

This module intentionally has no file access, inference, or evaluation imports.
Ownership selects native words by time alone; it does not establish which words
were spoken or guarantee a correct seam when native timestamp estimates disagree.
"""

from __future__ import annotations

import copy
import heapq
import math
import unicodedata

from .audio import reconcile_overlap

STRATEGIES = ("timestamp-iou", "midpoint-ownership")


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _normalized(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFC", text).casefold() if c.isalnum())


def _native_records(chunks: list[dict], level: str = "word") -> list[dict]:
    """Rebuild from raw native timing, never a previously reconciled transcript."""
    records = []
    for chunk in chunks:
        result = chunk.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("text"), str):
            raise TypeError("Each raw chunk needs its original recognized text")
        stamps = result.get("timestamp")
        native = stamps.get(level) if isinstance(stamps, dict) else None
        if not isinstance(native, list):
            raise TypeError(f"Complete native {level} timestamps are required")
        texts = []
        for native_index, stamp in enumerate(native):
            if not isinstance(stamp, dict) or not isinstance(stamp.get(level), str):
                raise TypeError(f"Native {level} evidence needs original text")
            text = stamp[level]
            if not text.strip():
                raise ValueError(f"Native {level} evidence contains empty text")
            start = _number(stamp.get("start"), f"Native {level} start")
            end = _number(stamp.get("end"), f"Native {level} end")
            if start < 0 or end < start:
                raise ValueError(f"Native {level} timing must satisfy 0 <= start <= end")
            texts.append(text)
            records.append(
                {
                    "start": start + chunk["offset_seconds"],
                    "end": end + chunk["offset_seconds"],
                    "text": text,
                    "chunk_index": chunk["index"],
                    "native_record_index": native_index,
                }
            )
        if _normalized(" ".join(texts)) != _normalized(result["text"]):
            raise ValueError(
                f"Native {level} timestamps do not cover all recognized chunk text; "
                "incomplete timing cannot safely reconstruct a transcript"
            )
    return records


def _validated_chunks(transcript: dict) -> list[dict]:
    if transcript.get("kind", "transcript") != "transcript":
        raise ValueError(
            "Reconciliation accepts ASR transcript artifacts, never evaluation references"
        )
    if transcript.get("input_provenance", "asr_experimental") not in {"asr_v1", "asr_experimental"}:
        raise ValueError("Reconciliation requires media-derived ASR evidence")
    chunks = (transcript.get("raw") or {}).get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError(
            "Raw per-chunk ASR evidence is required; reconciled records are insufficient"
        )
    previous_start, previous_end = None, None
    indices = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Raw ASR chunks must be objects")
        index = chunk.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index in indices:
            raise ValueError("Raw chunks need unique nonnegative integer indices")
        indices.add(index)
        start = _number(chunk.get("offset_seconds"), "Chunk offset")
        duration = _number(chunk.get("duration_seconds"), "Chunk duration")
        if start < 0 or duration <= 0:
            raise ValueError("Chunk offset must be nonnegative and duration positive")
        end = start + duration
        if previous_start is not None and (start <= previous_start or end < previous_end):
            raise ValueError("Raw chunks must retain chronological order and nondecreasing ends")
        previous_start, previous_end = start, end
    return chunks


def _ownership_intervals(chunks: list[dict]) -> list[dict]:
    intervals = []
    for position, chunk in enumerate(chunks):
        start = chunk["offset_seconds"]
        end = start + chunk["duration_seconds"]
        if position:
            previous = chunks[position - 1]
            previous_end = previous["offset_seconds"] + previous["duration_seconds"]
            if previous_end >= start:
                start = (previous_end + chunk["offset_seconds"]) / 2
        if position + 1 < len(chunks):
            following_start = chunks[position + 1]["offset_seconds"]
            if following_start <= end:
                end = (end + following_start) / 2
        if end < start:
            raise ValueError("Chunk windows yield a reversed ownership interval")
        intervals.append(
            {
                "chunk_index": chunk["index"],
                "start_seconds": start,
                "end_seconds": end,
                "start_inclusive": True,
                "end_inclusive": position == len(chunks) - 1,
            }
        )
    return intervals


def _conflict_pairs(records: list[dict], chunks: list[dict]):
    """Yield temporally competing input indices using two interval sweeps.

    Chunk windows must overlap for positive duration. Native intervals are then
    clipped to that shared window, including boundary points: the historical
    detector allows a touching pair when either original native record has zero
    duration. A native timestamp outside its chunk does not gain extra coverage.
    """
    windows = {
        chunk["index"]: (
            chunk["offset_seconds"],
            chunk["offset_seconds"] + chunk["duration_seconds"],
        )
        for chunk in chunks
    }
    by_chunk = {}
    for index, record in enumerate(records):
        by_chunk.setdefault(record["chunk_index"], []).append(index)

    active_chunks, chunk_ends = {}, []
    for chunk_index in sorted(windows, key=lambda index: (*windows[index], index)):
        start, end = windows[chunk_index]
        while chunk_ends and chunk_ends[0][0] <= start:
            _, expired = heapq.heappop(chunk_ends)
            del active_chunks[expired]
        for other_chunk in active_chunks:
            overlap_start = max(start, windows[other_chunk][0])
            overlap_end = min(end, windows[other_chunk][1])
            # Preserve the original strict chunk-window overlap requirement.
            if overlap_end <= overlap_start:
                continue
            events = []
            for side, member in enumerate((other_chunk, chunk_index)):
                for index in by_chunk.get(member, ()):
                    record = records[index]
                    native_start = max(record["start"], overlap_start)
                    native_end = min(record["end"], overlap_end)
                    if native_start <= native_end:
                        events.append((native_start, native_end, side, index))
            active_records, record_ends = [{}, {}], []
            for native_start, native_end, side, index in sorted(events):
                while record_ends and record_ends[0][0] < native_start:
                    _, expired_side, expired = heapq.heappop(record_ends)
                    del active_records[expired_side][expired]
                record = records[index]
                for other_index, other_end in active_records[1 - side].items():
                    other = records[other_index]
                    point = record["start"] == record["end"] or other["start"] == other["end"]
                    if min(native_end, other_end) == native_start and not point:
                        continue
                    yield min(index, other_index), max(index, other_index)
                active_records[side][index] = native_end
                heapq.heappush(record_ends, (native_end, side, index))
        active_chunks[chunk_index] = end
        heapq.heappush(chunk_ends, (end, chunk_index))


def _conflicts(records: list[dict], decisions: list[dict], chunks: list[dict]) -> list[dict]:
    """Report temporally competing text, preserving historical input ordering."""
    normalized = [_normalized(record["text"]) for record in records]
    pairs = sorted(
        (pair for pair in _conflict_pairs(records, chunks) if normalized[pair[0]] != normalized[pair[1]]),
        key=lambda pair: (pair[1], pair[0]),
    )
    conflicts = []
    for other_index, index in pairs:
        conflicts.append(
            {
                "record_indices": [other_index, index],
                "texts": [records[other_index]["text"], records[index]["text"]],
                "selected": [decisions[other_index]["selected"], decisions[index]["selected"]],
                "resolution": "ownership_only_no_semantic_judgment",
            }
        )
    return conflicts


def reconstruct_transcript(transcript: dict, strategy: str) -> dict:
    """Derive a candidate from raw native ASR chunks without reading references.

    The caller owns immutable artifact creation and processing runtime. This pure
    function preserves original raw chunk evidence and prior diagnostics, including
    evidence rejected by the selected strategy. Midpoint ownership requires complete
    native word timing; it never falls back to invented timing or partial words.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown reconciliation strategy: {strategy}")
    chunks = _validated_chunks(transcript)
    level = "word"
    if strategy == "midpoint-ownership":
        records = _native_records(chunks)
        intervals = _ownership_intervals(chunks)
        by_chunk = {interval["chunk_index"]: interval for interval in intervals}
        resolved, rejected, decisions = [], [], []
        for index, record in enumerate(records):
            interval = by_chunk[record["chunk_index"]]
            midpoint = (record["start"] + record["end"]) / 2
            selected = midpoint >= interval["start_seconds"] and (
                midpoint < interval["end_seconds"]
                or (interval["end_inclusive"] and midpoint == interval["end_seconds"])
            )
            decisions.append(
                {
                    "record_index": index,
                    "chunk_index": record["chunk_index"],
                    "native_record_index": record["native_record_index"],
                    "word_midpoint_seconds": midpoint,
                    "ownership_interval": dict(interval),
                    "selected": selected,
                    "reason": "midpoint_owned_by_chunk"
                    if selected
                    else "midpoint_outside_chunk_ownership",
                }
            )
            if selected:
                resolved.append(record)
            else:
                rejected.append({"record_index": index, "record": dict(record)})
        evidence = {
            "method": "midpoint_ownership_native_word_timestamps",
            "strategy": strategy,
            "parameters": {
                "boundary": "(earlier_chunk_end + later_chunk_start) / 2",
                "word_position": "(native_word_start + native_word_end) / 2",
                "interval_rule": "start inclusive, end exclusive; final end inclusive",
                "canonical_order": "original chunk order and native recognition order",
            },
            "ownership_intervals": intervals,
            "ownership_decisions": decisions,
            "rejected_records": rejected,
            "disagreements": _conflicts(records, decisions, chunks),
            "duplicates": [],
            "original_record_count": len(records),
            "retained_record_count": len(resolved),
            "rejected_record_count": len(rejected),
            "note": (
                "Rejected records are diagnostic alternatives, not canonical words. Ownership uses "
                "native timing alone; timestamp disagreement can still omit or duplicate seam words. "
                "Temporal conflicts do not establish a semantic winner."
            ),
        }
    else:
        try:
            records = _native_records(chunks)
        except (TypeError, ValueError) as word_error:
            try:
                records = _native_records(chunks, "segment")
                level = "segment"
            except (TypeError, ValueError):
                raise ValueError(
                    "Timestamp-IoU reconstruction needs complete native word or segment timing"
                ) from word_error
        resolved, evidence = reconcile_overlap(records, chunks)
        evidence["strategy"] = strategy
    result = copy.deepcopy(transcript)
    native = result.setdefault("native_evidence", {})
    previous = native.get("overlap_reconciliation")
    if previous is not None:
        evidence["prior_overlap_reconciliation"] = previous
    evidence["output_representation"] = f"native_{level}_intervals"
    evidence["source_records"] = records
    canonical = [{key: record[key] for key in ("start", "end", "text")} for record in resolved]
    native["overlap_reconciliation"] = evidence
    if level == "word":
        native["word_timestamps"] = copy.deepcopy(canonical)
    result["segments"] = canonical
    result["text"] = " ".join(record["text"] for record in resolved).strip()
    result.setdefault("settings", {})["reconciliation_strategy"] = strategy
    return result
