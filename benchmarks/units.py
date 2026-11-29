"""Deterministic translation inputs; these units are not display subtitle cues.

Reconstruction only joins existing cue text. Punctuation and pauses are fallible
sentence hints, not evidence that the transcription is correct. A source cue is
never split, discarded or truncated to satisfy a model's input budget.
"""

from __future__ import annotations

import math
import re
from typing import Any

from benchmarks.artifacts import validate_segments

STRATEGIES = ("segments", "sentences", "blocks", "context")
_TERMINAL = re.compile(r"[.!?…][\"'’”»\)\]]*$")
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sig|Sigg|Dott|Sr|Sra|St)\.$", re.IGNORECASE)


def validate_strategy(backend: str, strategy: str) -> None:
    """Reject prompting capabilities that the native model format does not have."""
    if strategy not in STRATEGIES and strategy != "bounded":
        raise ValueError(f"Unknown translation strategy: {strategy}")
    if strategy == "context" and backend not in {"eurollm", "omni", "qwen-omni"}:
        raise ValueError(
            f"{backend} does not support neighboring-dialogue instructions with strict source-ID "
            "output; use sentences or blocks in its native translation format"
        )


def _sentence_end(text: str) -> bool:
    stripped = text.rstrip()
    return bool(_TERMINAL.search(stripped)) and not bool(_ABBREVIATION.search(stripped))


def _join(records: list[dict[str, Any]]) -> str:
    return " ".join(record["text"].strip() for record in records if record["text"].strip())


def _unit(records: list[dict[str, Any]], reason: str, max_chars: int, max_seconds: float) -> dict:
    text = _join(records)
    start = min(record["start"] for record in records)
    end = max(record["end"] for record in records)
    oversize = len(text) > max_chars or end - start > max_seconds
    notes = []
    if oversize:
        notes.append(
            "An indivisible source cue exceeds the configured input bound; retained intact"
        )
    if not _sentence_end(text):
        notes.append("No terminal sentence punctuation; completeness requires review")
    if any(record["end"] <= record["start"] for record in records):
        notes.append("Source includes nonpositive cue durations; original timing retained")
    return {
        "source_ids": [record["source_id"] for record in records],
        "source_indices": [record["source_index"] for record in records],
        "start": start,
        "end": end,
        "text": text,
        "boundary_reason": reason,
        "sentence_boundary_heuristic": _sentence_end(text),
        "oversize": oversize,
        "screening_notes": notes,
    }


def _group(
    records: list[dict[str, Any]],
    *,
    sentences: bool,
    max_chars: int,
    max_seconds: float,
    gap_seconds: float,
) -> list[dict]:
    groups = []
    pending: list[dict[str, Any]] = []
    for record in records:
        if pending:
            proposed = pending + [record]
            span = max(r["end"] for r in proposed) - min(r["start"] for r in proposed)
            reason = None
            if record["start"] - pending[-1]["end"] > gap_seconds:
                reason = "pause"
            elif len(_join(proposed)) > max_chars:
                reason = "input_character_bound"
            elif span > max_seconds:
                reason = "input_duration_bound"
            if reason:
                groups.append(_unit(pending, reason, max_chars, max_seconds))
                pending = []
        pending.append(record)
        if sentences and _sentence_end(record["text"]):
            groups.append(_unit(pending, "sentence_punctuation", max_chars, max_seconds))
            pending = []
    if pending:
        groups.append(_unit(pending, "end_of_input", max_chars, max_seconds))
    return groups


def build_units(
    segments: list[dict],
    strategy: str = "segments",
    *,
    max_chars: int = 1200,
    max_seconds: float = 45.0,
    gap_seconds: float = 1.5,
    context_units: int = 1,
) -> list[dict]:
    """Join cues without changing source membership or inventing translated timings.

    Context uses a reconstructed sentence as the focus and whole neighboring
    sentences as context only. Omitted neighbors are recorded when the character
    budget prevents inclusion; text is never cut to fit. Model token budgets must
    also be checked by each adapter after its native template has been applied.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown translation strategy: {strategy}")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer")
    if isinstance(context_units, bool) or not isinstance(context_units, int) or context_units < 0:
        raise ValueError("context_units must be a nonnegative integer")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in (max_seconds, gap_seconds)
    ):
        raise ValueError("Duration and pause bounds must be finite and nonnegative")
    if max_seconds == 0:
        raise ValueError("max_seconds must be positive")
    source = validate_segments(segments)
    records = [
        dict(record, source_id=f"s{index + 1:06d}", source_index=index)
        for index, record in enumerate(source)
    ]
    if strategy == "segments":
        units = [_unit([record], "source_cue", max_chars, max_seconds) for record in records]
    else:
        units = _group(
            records,
            sentences=strategy != "blocks",
            max_chars=max_chars,
            max_seconds=max_seconds,
            gap_seconds=gap_seconds,
        )
    for index, unit in enumerate(units):
        unit["unit_id"] = f"u{index + 1:06d}"
        unit["strategy"] = strategy
        unit["input_characters"] = len(unit["text"])
    if strategy == "context":
        for index, unit in enumerate(units):
            previous, following, omitted = [], [], []
            used = len(unit["text"])
            # Prefer nearest neighbors, alternating preceding/following dialogue.
            for distance in range(1, context_units + 1):
                for neighbor_index in (index - distance, index + distance):
                    if not 0 <= neighbor_index < len(units):
                        continue
                    neighbor = units[neighbor_index]
                    cost = len(neighbor["text"]) + 1
                    if used + cost > max_chars:
                        omitted.append(
                            {"unit_id": neighbor["unit_id"], "reason": "input_character_bound"}
                        )
                        continue
                    used += cost
                    destination = previous if neighbor_index < index else following
                    destination.append((neighbor_index, neighbor))
            previous.sort()
            following.sort()
            unit["previous_text"] = " ".join(neighbor["text"] for _, neighbor in previous)
            unit["next_text"] = " ".join(neighbor["text"] for _, neighbor in following)
            unit["context_source_ids"] = {
                "previous": [
                    source_id for _, neighbor in previous for source_id in neighbor["source_ids"]
                ],
                "next": [
                    source_id for _, neighbor in following for source_id in neighbor["source_ids"]
                ],
            }
            unit["context_omissions"] = omitted
            unit["input_characters"] = used
    return units
