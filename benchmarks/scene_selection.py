"""Subtitle-only scene selection helpers, independent of inference and scoring.

Cue density describes embedded subtitle spans. It cannot establish whether speech
is quiet, overlapping, accented or obscured by noise; those labels need listening.
"""

from __future__ import annotations

import math
import re


def scene_density(cues: list[dict], start: float, duration: float) -> dict:
    """Count full intersecting cue text and the union of clipped subtitle spans.

    A cue crossing a boundary contributes its intact text, as dataset preparation
    does. Such cues are reported so a reviewer can correct partially heard words.
    SDH annotations remain included; this is not a spoken-word count.
    """
    if (
        any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in (start, duration)
        )
        or start < 0
        or duration <= 0
    ):
        raise ValueError("Scene start must be nonnegative and duration positive and finite")
    end = start + duration
    selected = [c for c in cues if c["end"] > start and c["start"] < end]
    spans = sorted((max(start, c["start"]), min(end, c["end"])) for c in selected)
    merged: list[list[float]] = []
    for left, right in spans:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(right, merged[-1][1])
        else:
            merged.append([left, right])
    words = sum(
        len(re.findall(r"\b[\w]+(?:['’][\w]+)*\b", re.sub(r"<[^>]+>", "", c["text"])))
        for c in selected
    )
    seconds = sum(right - left for left, right in merged)
    return {
        "cue_count": len(selected),
        "subtitle_token_count": words,
        "subtitle_tokens_per_minute": words * 60 / duration,
        "cue_span_seconds": seconds,
        "cue_span_fraction": seconds / duration,
        "boundary_crossing_cues": sum(c["start"] < start or c["end"] > end for c in selected),
        "measurement": "Full intersecting text with markup stripped, including SDH; clipped union of cue spans",
        "acoustic_difficulty": None,
        "acoustic_difficulty_reason": "Subtitle density is a selection heuristic; listening is required",
    }


def candidate_windows(
    cues: list[dict],
    media_duration: float,
    duration: float = 90.0,
    step: float = 30.0,
    minimum_tokens: int = 80,
) -> list[dict]:
    """Enumerate subtitle-dense windows without choosing a model or difficulty."""
    if not math.isfinite(media_duration) or media_duration <= 0:
        raise ValueError("Media duration must be positive and finite")
    # Reuse validation even when no complete window exists.
    scene_density([], 0.0, duration)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Window step must be positive and finite")
    if (
        isinstance(minimum_tokens, bool)
        or not isinstance(minimum_tokens, int)
        or minimum_tokens < 0
    ):
        raise ValueError("Minimum subtitle tokens must be a nonnegative integer")
    windows = []
    for index in range(max(0, math.floor((media_duration - duration) / step) + 1)):
        start = index * step
        density = scene_density(cues, start, duration)
        if density["subtitle_token_count"] >= minimum_tokens:
            windows.append(
                {"start_seconds": start, "duration_seconds": duration, "density": density}
            )
    return windows
