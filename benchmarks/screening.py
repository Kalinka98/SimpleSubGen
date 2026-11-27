"""Cheap experiment review signals, never semantic accuracy scores.

No model is imported here. The original output is not repaired or shortened.
Name, negation, meaning and naturalness still require independent bilingual review.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

_WORD = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
_NEGATION = {
    "it": {"non", "mai", "nessuno", "nessuna", "niente", "nulla"},
    "en": {
        "no",
        "not",
        "never",
        "nobody",
        "nothing",
        "neither",
        "nor",
        "don't",
        "doesn't",
        "didn't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "won't",
        "wouldn't",
        "can't",
        "cannot",
        "couldn't",
    },
    "de": {"nicht", "nie", "niemals", "niemand", "nichts", "kein", "keine", "keinen", "keiner"},
    "bg": {"не", "няма", "нямам", "никога", "никой", "нищо", "нито"},
}


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text).casefold().replace("’", "'"))


def _repeats(words: list[str], width: int) -> tuple[int, list[str]]:
    """Maximum consecutive phrase repetitions in O(number of words)."""
    maximum = 1 if len(words) >= width else 0
    phrase = words[:width]
    matching = 0
    for index in range(width, len(words)):
        matching = matching + 1 if words[index] == words[index - width] else 0
        count = 1 + matching // width
        if count > maximum:
            maximum = count
            phrase = words[index - width + 1 : index + 1]
    return maximum, phrase


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def screen_output(
    source: str,
    output: str,
    *,
    generation: dict[str, Any] | None = None,
    source_language: str | None = None,
    target_language: str | None = None,
    expected_ids: list[str] | None = None,
    actual_ids: list[str] | None = None,
    protected_terms: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Return review flags while preserving legitimate repetition and raw evidence.

    ``output_tokens`` must mean generated tokens, excluding an input prompt.
    ``output_sequence_tokens`` is the actual decoder sequence length, including
    special tokens, for comparing encoder-decoder ``sequence_limit`` settings.
    An observed limit hit is evidence of reaching the limit, not proof of its cause.
    Protected terms and permitted target spellings must be explicitly supplied;
    automatically inferred names are not used as ground truth.
    """
    if not isinstance(source, str) or not isinstance(output, str):
        raise TypeError("Source and output must be text")
    source_words, output_words = _words(source), _words(output)
    generation = generation or {}
    signals = []

    def flag(code: str, detail: Any, severity: str = "review") -> None:
        signals.append({"code": code, "severity": severity, "detail": detail})

    source_repeat, _ = _repeats(source_words, 1)
    output_repeat, phrase = _repeats(output_words, 1)
    if output_repeat >= 6 and output_repeat > source_repeat + 2:
        flag(
            "repeated_word",
            {
                "word": " ".join(phrase),
                "consecutive_repetitions": output_repeat,
                "source_maximum": source_repeat,
            },
        )
    repeated_phrases = []
    for width in range(2, min(8, len(output_words) // 4) + 1):
        count, phrase = _repeats(output_words, width)
        source_count, _ = _repeats(source_words, width)
        if count >= 4 and count > source_count + 1:
            repeated_phrases.append(
                {
                    "phrase": " ".join(phrase),
                    "width_words": width,
                    "consecutive_repetitions": count,
                    "source_maximum": source_count,
                }
            )
    if repeated_phrases:
        flag("repeated_phrase", repeated_phrases)
    character_ratio = len(output.strip()) / len(source.strip()) if source.strip() else None
    word_ratio = len(output_words) / len(source_words) if source_words else None
    if (character_ratio is not None and character_ratio >= 4 and len(output.strip()) >= 40) or (
        word_ratio is not None and word_ratio >= 4 and len(output_words) >= 12
    ):
        flag(
            "length_expansion",
            {
                "character_ratio": character_ratio,
                "word_ratio": word_ratio,
                "interpretation": "Possible additions; legitimate expansion is possible",
            },
        )
    if source.strip() and not output.strip():
        flag("empty_output", "Nonempty source has no translation", "error")
    elif len(source_words) >= 12 and len(output_words) < 4 and word_ratio < 0.2:
        flag("possible_missing_dialogue", "Large word-count contraction requires bilingual review")
    elif not source.strip() and output.strip():
        flag("output_for_empty_source", "Dialogue generated for an empty source", "error")

    limit_evidence = []
    for actual_key, limit_key in (
        ("output_tokens", "max_new_tokens"),
        ("output_sequence_tokens", "sequence_limit"),
    ):
        actual, limit = generation.get(actual_key), generation.get(limit_key)
        if _finite_number(actual) and _finite_number(limit) and limit > 0 and actual >= limit:
            limit_evidence.append(
                {
                    "observed_field": actual_key,
                    "observed": actual,
                    "limit_field": limit_key,
                    "limit": limit,
                }
            )
    if limit_evidence:
        flag("output_token_limit", limit_evidence)
    if output.strip() and (limit_evidence or output.rstrip().endswith((",", ";", ":", "—", "-"))):
        flag(
            "possibly_incomplete_output",
            "Limit hit or trailing continuation punctuation; inspect raw generation",
        )

    if expected_ids is not None:
        expected = Counter(expected_ids)
        actual = Counter(actual_ids or [])
        duplicates = sorted(identifier for identifier, count in actual.items() if count > 1)
        missing = sorted((expected - actual).elements())
        extra = sorted((actual - expected).elements())
        if missing or extra or duplicates or actual_ids is None:
            flag(
                "source_mapping_failure",
                {
                    "missing_ids": missing,
                    "extra_ids": extra,
                    "duplicate_ids": duplicates,
                    "parsed_ids_available": actual_ids is not None,
                },
                "error",
            )
        elif actual_ids != expected_ids:
            flag("source_order_changed", "IDs are present but their order changed; map explicitly")
    if generation.get("structured_output_valid") is False:
        flag(
            "invalid_structured_output", "Output failed the required native JSON contract", "error"
        )

    letters = [character for character in output if character.isalpha()]
    cyrillic = sum("CYRILLIC" in unicodedata.name(character, "") for character in letters)
    cyrillic_fraction = cyrillic / len(letters) if letters else None
    if len(letters) >= 20 and (
        (target_language == "bg" and cyrillic_fraction < 0.15)
        or (target_language == "en" and cyrillic_fraction > 0.5)
    ):
        flag(
            "target_script_mismatch",
            {
                "target_language": target_language,
                "cyrillic_letter_fraction": cyrillic_fraction,
                "interpretation": "Script screening does not establish language identity",
            },
        )
    source_negations = set(source_words) & _NEGATION.get(source_language, set())
    target_negations = set(output_words) & _NEGATION.get(target_language, set())
    if source_negations and target_language in _NEGATION and output_words and not target_negations:
        flag(
            "possible_negation_loss",
            {
                "source_markers": sorted(source_negations),
                "interpretation": "Lexical hint only; equivalent phrasing may be valid",
            },
        )
    for source_term, variants in (protected_terms or {}).items():
        if not isinstance(source_term, str) or not isinstance(variants, list) or not variants:
            raise ValueError("Protected terms require nonempty lists of permitted target spellings")
        if not all(isinstance(variant, str) and variant.strip() for variant in variants):
            raise ValueError("Protected term spellings must be nonempty strings")
        source_contains_term = bool(
            re.search(
                r"(?<!\w)" + re.escape(source_term.casefold()) + r"(?!\w)",
                source.casefold(),
            )
        )
        output_contains_variant = any(
            re.search(r"(?<!\w)" + re.escape(variant.casefold()) + r"(?!\w)", output.casefold())
            for variant in variants
        )
        if source_contains_term and not output_contains_variant:
            flag(
                "protected_term_missing",
                {
                    "source_term": source_term,
                    "permitted_spellings": variants,
                    "interpretation": "Review possible name or terminology change",
                },
            )

    return {
        "method": "heuristic_screening_not_accuracy",
        "status": "review" if signals else "no_flags",
        "requires_review": bool(signals),
        "signals": signals,
        "measurements": {
            "source_characters": len(source),
            "output_characters": len(output),
            "source_words": len(source_words),
            "output_words": len(output_words),
            "character_expansion_ratio": character_ratio,
            "word_expansion_ratio": word_ratio,
            "maximum_repeated_word_run": output_repeat,
            "cyrillic_letter_fraction": cyrillic_fraction,
        },
        "unavailable_checks": {
            "semantic_accuracy": "Requires independent bilingual evidence; no_flags does not imply correctness",
            "invented_or_missing_meaning": "Length and emptiness signals cannot determine faithfulness",
            "name_correctness": "Only explicitly supplied protected spellings can be checked lexically",
            "context_consistency": "Requires comparison across dialogue and independent human review",
            "language_identity": "Only limited script consistency is checked; Latin-script languages are not distinguished",
            "token_limit": None
            if limit_evidence
            else "No observed limit hit; missing token evidence cannot exclude one",
        },
    }
