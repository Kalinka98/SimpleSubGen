"""Versioned, reference-independent translation review signals.

This CPU-only module consumes owned English source units and model outputs. It
does not load references, translate text, select winners, or repair candidates.
Lexical evidence cannot establish whether an output is a faithful translation.
The older per-output screening contract is deliberately left unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations

from .screening import screen_output

SCREENING_VERSION = "translation-review-signals-v1"
_WORD = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
_LATIN_PHRASE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?(?:[ \t]+[A-Za-z]+(?:['’][A-Za-z]+)?){2,}")
# These are metalinguistic instruction families, not expected scene translations.
_INSTRUCTIONS = {
    "translate_directive": re.compile(
        r"\btranslate (?:the |this |only |following |current )|"
        r"\btranslation requirements\b|"
        r"\bпрев(?:еждан(?:е|ето)|ед(?:и|ете))\b.{0,65}\b(?:диалог|текст|език|български)",
        re.IGNORECASE,
    ),
    "output_directive": re.compile(
        r"\b(?:return|output|provide) only (?:the )?translation\b|"
        r"\b(?:do not|don't) (?:include|return) (?:explanations|markdown|json)\b|"
        r"\b(?:само превод(?:а|ът)?|без обяснения|не (?:включвайте|връщайте))\b",
        re.IGNORECASE,
    ),
    "preservation_directive": re.compile(
        r"\bpreserve (?:meaning|names|titles|negation|repetitions)\b|"
        r"\b(?:запазете|запазват се)\b.{0,80}\b(?:имена|смисъл|отрицание|повторения)\b",
        re.IGNORECASE,
    ),
    "context_label": re.compile(
        r"(?:^|\n)\s*(?:(?:previous|current|following) dialogue|"
        r"(?:предишен|текущ|следващ) диалог)\s*:",
        re.IGNORECASE,
    ),
}
_COMMENTARY = re.compile(
    r"(?:^|\n)\s*(?:here(?:'s| is) (?:the |your )?translation|"
    r"(?:translation|explanation|translator(?:'s)? note)\s*:|"
    r"ето (?:и )?(?:превод(?:а|ът)?|преведения)|"
    r"(?:превод|обяснение|бележка на преводача)\s*:|```)",
    re.IGNORECASE,
)
_COMMON_ENGLISH = set(
    "about after again against almost already also always another anything around because before being "
    "between both came come could coming does doing don't down each even every everybody everything "
    "first from getting give going good great have haven't having here herself himself how into "
    "just keep know last like little look made make many maybe more most much must myself need never "
    "next nothing only other over people please really right said same saying says should since some "
    "someone something still such take tell than that that's their them then there there's these "
    "they they're thing things think this those through time told very want wasn't well were what "
    "what's when where which while who why will with won't would yeah yes your you're yourself".split()
)


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text).casefold().replace("’", "'"))


def _ratio(left: list[str], right: list[str]) -> float:
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def _signal(code: str, evidence: dict, *, uncertainty: str) -> dict:
    return {"code": code, "severity": "review", "evidence": evidence, "uncertainty": uncertainty}


def _spans(pattern: re.Pattern, text: str) -> list[dict]:
    return [
        {"text": match.group(), "char_span": [match.start(), match.end()]}
        for match in pattern.finditer(text)
    ]


def _prepare(document: dict, frozen_units: dict | list | None) -> tuple[list[dict], dict]:
    if not isinstance(document, dict) or document.get("kind") != "translation":
        raise ValueError("Screening requires a translation artifact")
    rows = document.get("units")
    if not isinstance(rows, list):
        raise ValueError("Translation units must be a list")
    identifiers = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Translation units must be objects")
        if not isinstance(row.get("unit_id"), str) or not row["unit_id"]:
            raise ValueError("Every output requires an owned unit identity")
        identifiers.append(row["unit_id"])
        if not isinstance(row.get("source_text"), str) or not isinstance(row.get("text"), str):
            raise ValueError("Owned source and candidate text must be strings")
        if row.get("raw_output") is not None and not isinstance(row["raw_output"], str):
            raise ValueError("Raw candidate evidence must be text or null")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate owned unit identities")
    if frozen_units is None:
        return rows, {}
    frozen = frozen_units.get("units") if isinstance(frozen_units, dict) else frozen_units
    if (
        not isinstance(frozen, list)
        or any(not isinstance(unit, dict) for unit in frozen)
        or [unit.get("unit_id") for unit in frozen] != identifiers
    ):
        raise ValueError("Frozen units must match every candidate identity in order")
    for row, unit in zip(rows, frozen, strict=True):
        if row["source_text"] != unit.get("text"):
            raise ValueError("Frozen unit source text mismatch")
        for key in ("source_ids", "start", "end"):
            if row.get(key) != unit.get(key):
                raise ValueError(f"Frozen unit {key} mismatch")
        if row.get("source_ownership", {}).get("owned_char_span") != unit.get("owned_char_span"):
            raise ValueError("Frozen source ownership mismatch")
    by_id = {unit["unit_id"]: unit for unit in frozen}
    for index, unit in enumerate(frozen):
        context = unit.get("context_unit_ids") or {}
        if not isinstance(context, dict) or set(context) - {"previous", "next"}:
            raise ValueError("Frozen context must distinguish previous and next neighbors")
        for direction, step, text_key in (("previous", -1, "previous_text"), ("next", 1, "next_text")):
            neighbor_ids = context.get(direction, [])
            if (
                not isinstance(neighbor_ids, list)
                or any(not isinstance(identifier, str) for identifier in neighbor_ids)
                or len(neighbor_ids) != len(set(neighbor_ids))
            ):
                raise ValueError("Frozen context needs unique neighbor identities")
            positions = []
            for identifier in neighbor_ids:
                if identifier not in by_id or identifier == unit["unit_id"]:
                    raise ValueError("Frozen context identifies an unknown or owned unit")
                position = identifiers.index(identifier)
                if (position - index) * step <= 0:
                    raise ValueError("Frozen context direction mismatch")
                positions.append(position)
            if positions != sorted(positions):
                raise ValueError("Frozen context order mismatch")
            expected_text = "".join(by_id[i]["text"] for i in neighbor_ids)
            if unit.get(text_key, "") != expected_text:
                raise ValueError("Frozen context text mismatch")
    return rows, by_id


def _unit_signals(row: dict, source_language: str | None, target_language: str | None) -> dict:
    source, output = row["source_text"], row["text"]
    source_words, output_words = _words(source), _words(output)
    baseline = screen_output(
        source, output, generation=row.get("generation"),
        source_language=source_language, target_language=target_language,
    )
    signals = []
    candidate_fields = {"text": output}
    if isinstance(row.get("raw_output"), str) and row["raw_output"] != output:
        candidate_fields["raw_output"] = row["raw_output"]
    for field, candidate in candidate_fields.items():
        instruction_matches = {
            family: _spans(pattern, candidate)
            for family, pattern in _INSTRUCTIONS.items()
            if pattern.search(candidate)
        }
        if len(instruction_matches) >= 2 or "context_label" in instruction_matches:
            signals.append(_signal(
                "possible_prompt_instruction_echo",
                {"candidate_field": field, "matched_instruction_families": instruction_matches},
                uncertainty="Metalinguistic language may itself be spoken dialogue; compare the owned source",
            ))
        commentary = _spans(_COMMENTARY, candidate)
        if commentary:
            signals.append(_signal(
                "possible_surrounding_commentary", {"candidate_field": field, "matches": commentary},
                uncertainty="A dialogue may legitimately mention a translation or an explanation",
            ))
    if source_words and len(source_words) <= 4 and len(output_words) >= 12 and len(output_words) >= 4 * len(source_words):
        signals.append(_signal(
            "extreme_short_input_expansion",
            {"source_words": len(source_words), "output_words": len(output_words),
             "word_ratio": len(output_words) / len(source_words)},
            uncertainty="Expansion is not proof of invented meaning; short expressions can require paraphrase",
        ))
    if source_language == "en" and target_language == "bg":
        latin = _spans(_LATIN_PHRASE, output)
        if latin:
            signals.append(_signal(
                "possible_unexpected_source_language_text", {"latin_word_sequences": latin},
                uncertainty="Script is not language identification; names, quotations and code switching may be valid",
            ))
        source_sequences = {
            tuple(source_words[index:index + 3]) for index in range(max(0, len(source_words) - 2))
        }
        copied = sorted({
            tuple(output_words[index:index + 3])
            for index in range(max(0, len(output_words) - 2))
            if tuple(output_words[index:index + 3]) in source_sequences
            and all(re.fullmatch(r"[a-z']+", word) for word in output_words[index:index + 3])
        })
        if copied:
            signals.append(_signal(
                "source_phrase_retained", {"matching_three_word_sequences": [list(words) for words in copied]},
                uncertainty="Retaining names or quoted source language can be intentional",
            ))
    return {
        "unit_id": row["unit_id"], "source_ids": copy.deepcopy(row.get("source_ids")),
        "start": row.get("start"), "end": row.get("end"),
        "source_text": source, "text": output, "raw_output": row.get("raw_output"),
        "source_ownership": copy.deepcopy(row.get("source_ownership")),
        "generation": copy.deepcopy(row.get("generation")),
        "baseline_screening": baseline, "signals": signals,
    }


def _duplicate_pairs(rows: list[dict]) -> list[tuple[int, int, float, float]]:
    """Index four-word output shingles, bounding expensive comparison to shared text."""
    output_words = [_words(row["text"]) for row in rows]
    source_words = [_words(row["source_text"]) for row in rows]
    buckets = defaultdict(list)
    for index, words in enumerate(output_words):
        if len(words) >= 4:
            for shingle in set(tuple(words[pos:pos + 4]) for pos in range(len(words) - 3)):
                buckets[shingle].append(index)
    shared = Counter(pair for bucket in buckets.values() for pair in combinations(bucket, 2))
    matches = []
    for left, right in sorted(shared):
        if source_words[left] == source_words[right]:
            continue  # Repeated source dialogue may legitimately repeat its translation.
        a, b = output_words[left], output_words[right]
        exact = a == b
        if not exact and (min(len(a), len(b)) < 8 or shared[left, right] < 2):
            continue
        source_ratio = _ratio(source_words[left], source_words[right])
        output_ratio = 1.0 if exact else _ratio(a, b)
        if output_ratio >= 0.82 and source_ratio <= 0.65:
            matches.append((left, right, output_ratio, source_ratio))
    return matches


def _recurring_terms(rows: list[dict], units: list[dict]) -> list[dict]:
    occurrences = defaultdict(list)
    for index, row in enumerate(rows):
        for word in sorted(set(_words(row["source_text"]))):
            if len(word) >= 4 and word not in _COMMON_ENGLISH and re.fullmatch(r"[a-z]+", word):
                occurrences[word].append(index)
    evidence = []
    for term, indices in sorted(occurrences.items()):
        if len(indices) < 2:
            continue
        retained = [term in _words(rows[index]["text"]) for index in indices]
        identical_source_variants = defaultdict(set)
        for index in indices:
            identical_source_variants[tuple(_words(rows[index]["source_text"]))].add(tuple(_words(rows[index]["text"])))
        causes = []
        if any(retained) and not all(retained):
            causes.append("source_spelling_retained_in_some_outputs_only")
        if any(len(variants) > 1 for variants in identical_source_variants.values()):
            causes.append("different_outputs_for_identical_source_text")
        record = {
            "source_term": term, "source_only_discovery": "Recurring non-stopword spelling; not a glossary or named-entity assertion",
            "occurrences": [
                {"unit_id": rows[index]["unit_id"], "source_text": rows[index]["source_text"],
                 "output_text": rows[index]["text"], "source_spelling_retained": kept}
                for index, kept in zip(indices, retained, strict=True)
            ],
            "variation_evidence": causes,
            "interpretation": "No source-to-target term alignment is inferred; translated forms require bilingual review",
        }
        evidence.append(record)
        if causes:
            for index in indices:
                units[index]["signals"].append(_signal(
                    "potential_terminology_inconsistency",
                    {"source_term": term, "unit_ids": [rows[i]["unit_id"] for i in indices], "variation_evidence": causes},
                    uncertainty="Inflection, synonyms, quotations and legitimate context changes can explain variation",
                ))
    return evidence


def screen_translation(document: dict, frozen_units: dict | list | None = None) -> dict:
    """Return review evidence without modifying inputs or consuming references.

    ``frozen_units`` may be the saved unit document or its ordered unit list.
    When supplied, ownership, source text and declared context are checked before
    cross-unit evidence is used. Exact artifact byte hashes remain the caller's
    responsibility; the digest here identifies the supplied JSON object only.
    """
    rows, frozen_by_id = _prepare(document, frozen_units)
    units = [_unit_signals(row, document.get("source_language"), document.get("language")) for row in rows]
    relationships = []
    for left, right, output_ratio, source_ratio in _duplicate_pairs(rows):
        a, b = rows[left], rows[right]
        evidence = {
            "unit_ids": [a["unit_id"], b["unit_id"]],
            "source_texts": [a["source_text"], b["source_text"]],
            "output_texts": [a["text"], b["text"]],
            "output_token_sequence_similarity": output_ratio,
            "source_token_sequence_similarity": source_ratio,
        }
        duplicate = _signal(
            "suspicious_cross_unit_duplicate", evidence,
            uncertainty="Different sources can have the same faithful translation; this evidence identifies no incorrect owner",
        )
        relationships.append(duplicate)
        for index in (left, right):
            units[index]["signals"].append(copy.deepcopy(duplicate))
        context_relations = []
        for owner, neighbor in ((a, b), (b, a)):
            context = frozen_by_id.get(owner["unit_id"], {}).get("context_unit_ids") or {}
            for direction in ("previous", "next"):
                if neighbor["unit_id"] in context.get(direction, []):
                    context_relations.append({"owner_unit_id": owner["unit_id"], "neighbor_unit_id": neighbor["unit_id"], "direction": direction})
        if context_relations:
            contamination = _signal(
                "potential_context_contamination", {**evidence, "declared_context_relationships": context_relations},
                uncertainty="Outputs resemble declared neighbors; lexical evidence cannot determine which translation is faithful",
            )
            relationships.append(contamination)
            for index in (left, right):
                units[index]["signals"].append(copy.deepcopy(contamination))
    recurrence = _recurring_terms(rows, units)
    counts = Counter(signal["code"] for unit in units for signal in unit["signals"])
    for unit in units:
        unit["requires_review"] = bool(unit["signals"] or unit["baseline_screening"]["requires_review"])
    return {
        "schema_version": 1, "kind": "translation_quality_screening", "screening_version": SCREENING_VERSION,
        "method": "reference_independent_review_signals_not_semantic_accuracy",
        "candidate_json_object_sha256": hashlib.sha256(json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "candidate_identity": {key: document.get(key) for key in ("source_transcript_sha256", "method", "strategy", "route", "source_language", "language")},
        "frozen_source_units_validated": frozen_units is not None,
        "units": units, "cross_unit_signals": relationships, "recurring_term_evidence": recurrence,
        "summary": {"unit_count": len(units), "units_requiring_review": sum(unit["requires_review"] for unit in units), "signal_counts": dict(sorted(counts.items()))},
        "policy": {"references_used": False, "outputs_modified": False, "winner_selection": False, "automatic_repair": False},
        "limitations": [
            "No flags, successful execution, EOS and absence of generation caps do not imply semantic correctness.",
            "Patterns cover English/Bulgarian metalinguistic text and English-to-Bulgarian script evidence; other languages may evade checks.",
            "Prompt echoes and commentary may themselves be legitimate spoken dialogue; false positives require source-based review.",
            "Cross-unit similarity cannot identify the faithful owner or detect all translations of the wrong neighbor.",
            "Recurring terms are discovered from source spelling only; translated terminology, synonyms, inflection and semantic consistency are not established.",
            "No audio, reference text, expected Bulgarian spellings, terminology correction table or language model is consulted.",
        ],
    }
