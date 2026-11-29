"""Experimental, reversible target display formatting; no inference or retiming.

Only whitespace changes. Every original character remains in ``edit_map`` so
even tabs, existing newlines, and repeated spaces can be restored exactly. The
duration and gap defaults are provisional diagnostics, not timing decisions.
"""

from __future__ import annotations

import math
import re

METHODOLOGY = "subtitle-formatting-v1"
DEFAULT_CONFIGURATION = {
    "max_lines": 2,
    "max_line_chars": 42,
    "preferred_cps": 17.0,
    "warning_cps": 20.0,
    "min_duration_seconds": 1.0,
    "max_duration_seconds": 7.0,
    "min_gap_seconds": 0.08,
}
_PARTS = re.compile(r"\s+|\S+")


def _configuration(configuration: dict | None) -> dict:
    if configuration is not None and not isinstance(configuration, dict):
        raise TypeError("configuration must be a dictionary or None")
    supplied = dict(configuration or {})
    if "line_chars" in supplied:
        alias = supplied.pop("line_chars")
        if "max_line_chars" in supplied and supplied["max_line_chars"] != alias:
            raise ValueError("line_chars and max_line_chars disagree")
        supplied["max_line_chars"] = alias
    if any(not isinstance(key, str) for key in supplied):
        raise TypeError("configuration keys must be strings")
    unknown = supplied.keys() - DEFAULT_CONFIGURATION.keys()
    if unknown:
        raise ValueError(f"Unknown formatting configuration: {', '.join(sorted(unknown))}")
    result = {**DEFAULT_CONFIGURATION, **supplied}
    for key in ("max_lines", "max_line_chars"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in DEFAULT_CONFIGURATION.keys() - {"max_lines", "max_line_chars"}:
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{key} must be a finite number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite non-negative number")
        result[key] = float(value)
    if result["preferred_cps"] <= 0 or result["warning_cps"] < result["preferred_cps"]:
        raise ValueError("warning_cps must be at least preferred_cps, and both must be positive")
    if result["max_duration_seconds"] <= result["min_duration_seconds"]:
        raise ValueError("max_duration_seconds must exceed min_duration_seconds")
    return result


def _capitalized(word: str) -> bool:
    # A spelling heuristic only: adjacent title-cased words may be a name.
    letters = "".join(character for character in word if character.isalpha())
    return (
        bool(letters)
        and letters[0].isupper()
        and (len(letters) == 1 or any(character.islower() for character in letters[1:]))
    )


def _break_cost(words: list[str], boundary: int) -> tuple[int, int]:
    left, right = words[boundary - 1], words[boundary]
    name_split = int(_capitalized(left) and _capitalized(right))
    ending = left.rstrip("\"'”’)]}")
    punctuation_cost = 0 if ending.endswith((".", "!", "?", ";", ":")) else 1
    if not ending.endswith((".", "!", "?", ";", ":", ",", "—", "–", "-")):
        punctuation_cost = 2
    return name_split, punctuation_cost


def _line_boundaries(words: list[str], max_lines: int, limit: int) -> list[int]:
    """Prefer fitting, balanced phrase breaks, keeping complete words throughout."""
    if not words:
        return []
    prefix = [0]
    required_lines, current_length = 1, 0
    for word in words:
        prefix.append(prefix[-1] + len(word))
        if current_length and current_length + 1 + len(word) > limit:
            required_lines += 1
            current_length = 0
        current_length += len(word) + bool(current_length)
    count = min(max_lines, required_lines, len(words))
    if count == 1:
        return [len(words)]

    def length(start: int, end: int) -> int:
        return prefix[end] - prefix[start] + end - start - 1

    ideal = length(0, len(words)) / count

    def line_cost(start: int, end: int) -> tuple[int, int, float]:
        size = length(start, end)
        names, punctuation = _break_cost(words, end) if end < len(words) else (0, 0)
        return max(0, size - limit) ** 2, names, (size - ideal) ** 2 + punctuation * 32

    def add(left: tuple, right: tuple) -> tuple:
        return tuple(a + b for a, b in zip(left, right))

    # The ordinary one-/two-line profile stays linear even for a very long cue.
    if count == 2:
        boundary = min(
            range(1, len(words)),
            key=lambda index: (add(line_cost(0, index), line_cost(index, len(words))), index),
        )
        return [boundary, len(words)]

    # More lines are an explicit caller override. Dynamic programming avoids
    # arbitrary greedy breaks that could overflow when a complete fit exists.
    states = {0: ((0, 0, 0.0), [])}
    for line_number in range(count):
        following = {}
        for end in range(line_number + 1, len(words) - (count - line_number - 1) + 1):
            candidates = [
                (add(score, line_cost(start, end)), boundaries + [end])
                for start, (score, boundaries) in states.items()
                if start < end
            ]
            if candidates:
                following[end] = min(candidates)
        states = following
    return states[len(words)][1]


def _diagnostics(lines: list[str], normalized: str, duration: float | None, config: dict) -> dict:
    lengths = [len(line) for line in lines]
    overflow = [
        {"line_number": index + 1, "length": size, "limit": config["max_line_chars"]}
        for index, size in enumerate(lengths)
        if size > config["max_line_chars"]
    ]
    flags, unsatisfied, unassessed = [], [], ["min_gap_seconds"]
    if overflow:
        flags.append("line_overflow")
        unsatisfied.append("max_line_chars")
    too_many = len(lines) > config["max_lines"]
    if too_many:
        flags.append("too_many_lines")
        unsatisfied.append("max_lines")
    if not normalized:
        flags.append("empty_text")
    cps = None
    if duration is None:
        duration_status, cps_reason = "unknown", "duration_not_provided"
        unassessed.extend(["reading_speed", "duration_seconds"])
    elif duration <= 0:
        duration_status, cps_reason = "non_positive", "duration_must_be_positive"
        flags.append("non_positive_duration")
        unsatisfied.append("positive_duration_seconds")
        unassessed.append("reading_speed")
    else:
        cps, cps_reason = len(normalized) / duration, None
        duration_status = "within_provisional_range"
        if duration < config["min_duration_seconds"]:
            duration_status = "below_minimum"
            flags.append("duration_below_minimum")
            unsatisfied.append("min_duration_seconds")
        elif duration > config["max_duration_seconds"]:
            duration_status = "above_maximum"
            flags.append("duration_above_maximum")
            unsatisfied.append("max_duration_seconds")
        if cps > config["preferred_cps"]:
            flags.append("reading_speed_above_preferred")
            unsatisfied.append("preferred_cps")
        if cps > config["warning_cps"]:
            flags.append("reading_speed_above_warning")
            unsatisfied.append("warning_cps")
    return {
        "line_count": len(lines),
        "line_lengths": lengths,
        "overflow_lines": overflow,
        "too_many_lines": too_many,
        "display_constraints_satisfied": not overflow and not too_many,
        "unsatisfied_constraints": unsatisfied,
        "unassessed_constraints": unassessed,
        "cps": cps,
        "cps_reason": cps_reason,
        "cps_character_count": len(normalized),
        "cps_character_basis": "normalized_text_including_spaces_and_punctuation",
        "duration_seconds": duration,
        "duration_status": duration_status,
        "gap_status": "unknown",
        "gap_reason": "neighbor_timing_not_provided",
        "timing_policy": "provisional_diagnostics_only_no_retiming",
        "flags": flags,
    }


def format_target_phrase(
    text: str, *, configuration: dict | None = None, duration_seconds: float | None = None
) -> dict:
    """Return display text, reversible whitespace edits, and reading diagnostics.

    This does not translate, correct, shorten, split words, or alter timings.
    An impossible line limit produces complete overflowing lines and explicit
    violations. ``line_chars`` is accepted as an alias for ``max_line_chars``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    config = _configuration(configuration)
    if duration_seconds is not None:
        if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, (int, float)):
            raise TypeError("duration_seconds must be a finite number or None")
        if not math.isfinite(duration_seconds):
            raise ValueError("duration_seconds must be finite")
        duration_seconds = float(duration_seconds)

    matches = list(_PARTS.finditer(text))
    words = [match.group() for match in matches if not match.group().isspace()]
    normalized = " ".join(words)
    boundaries = _line_boundaries(words, config["max_lines"], config["max_line_chars"])
    breaks = set(boundaries[:-1])
    lines, start = [], 0
    for end in boundaries:
        lines.append(" ".join(words[start:end]))
        start = end
    display = "\n".join(lines)
    ledger, normalization, wrapping = [], [], []
    displayed_offset = normalized_offset = word_number = 0
    for match in matches:
        raw = match.group()
        raw_span = [match.start(), match.end()]
        if raw.isspace():
            middle = word_number > 0 and word_number < len(words)
            replacement = " " if middle else ""
            displayed = "\n" if middle and word_number in breaks else replacement
            operation = "wrap_whitespace" if displayed == "\n" else "normalize_whitespace"
            if raw != replacement:
                normalization.append(
                    {"raw_span": raw_span, "raw_text": raw, "replacement": replacement}
                )
            if displayed == "\n":
                wrapping.append(
                    {
                        "raw_span": raw_span,
                        "normalized_span": [normalized_offset, normalized_offset + 1],
                        "replacement": "\n",
                    }
                )
        else:
            displayed = replacement = raw
            operation = "retain_text"
            word_number += 1
        ledger.append(
            {
                "raw_span": raw_span,
                "display_span": [displayed_offset, displayed_offset + len(displayed)],
                "raw_text": raw,
                "display_text": displayed,
                "operation": operation,
            }
        )
        normalized_offset += len(replacement)
        displayed_offset += len(displayed)
    result = {
        "methodology": METHODOLOGY,
        "raw_text": text,
        "normalized_text": normalized,
        "display_text": display,
        "lines": lines,
        "configuration": config,
        "edit_map": ledger,
        "normalization_edits": normalization,
        "line_break_edits": wrapping,
        "diagnostics": _diagnostics(lines, normalized, duration_seconds, config),
    }
    restore_display(result)
    return result


def restore_display(formatting: dict) -> str:
    """Validate the complete raw/display ledger and reconstruct the exact input.

    Reject missing, overlapping, reordered, truncated, or content-changing ledger
    entries. The redundant raw text is checked, rather than used as a shortcut.
    """
    if not isinstance(formatting, dict):
        raise TypeError("formatting must be a dictionary")
    raw, display, ledger = (
        formatting.get("raw_text"),
        formatting.get("display_text"),
        formatting.get("edit_map"),
    )
    if not isinstance(raw, str) or not isinstance(display, str) or not isinstance(ledger, list):
        raise TypeError("Formatting requires raw_text, display_text, and edit_map")
    restored, shown = [], []
    raw_offset = display_offset = 0
    for item in ledger:
        if not isinstance(item, dict):
            raise TypeError("Invalid edit map entry")
        original, replacement = item.get("raw_text"), item.get("display_text")
        if not isinstance(original, str) or not original or not isinstance(replacement, str):
            raise ValueError("Invalid edit map text")
        if item.get("raw_span") != [raw_offset, raw_offset + len(original)]:
            raise ValueError("Edit map does not cover raw text contiguously")
        if item.get("display_span") != [display_offset, display_offset + len(replacement)]:
            raise ValueError("Edit map does not cover display text contiguously")
        operation = item.get("operation")
        if operation == "retain_text":
            valid = (
                not any(character.isspace() for character in original) and original == replacement
            )
        elif operation == "normalize_whitespace":
            valid = original.isspace() and replacement in ("", " ")
        elif operation == "wrap_whitespace":
            valid = original.isspace() and replacement == "\n"
        else:
            valid = False
        if not valid:
            raise ValueError("Edit map changes non-whitespace content or has an invalid operation")
        restored.append(original)
        shown.append(replacement)
        raw_offset += len(original)
        display_offset += len(replacement)
    reconstructed = "".join(restored)
    if reconstructed != raw or "".join(shown) != display:
        raise ValueError("Edit map does not reconstruct the recorded raw and display text")
    if " ".join(reconstructed.split()) != formatting.get("normalized_text"):
        raise ValueError("Normalized text does not preserve the original words")
    if " ".join(display.split()) != formatting.get("normalized_text"):
        raise ValueError("Display text does not preserve the original words")
    if formatting.get("lines") != (display.split("\n") if display else []):
        raise ValueError("Recorded lines do not match display text")
    return reconstructed
