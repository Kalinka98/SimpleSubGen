"""Bounded, reference-independent correspondence between recognition hypotheses.

This pure module reads no files and selects no transcript.  Times remain interval
bounds supplied by each recognizer; no interpolation creates word timestamps.
"""

from __future__ import annotations

import copy
import math
import unicodedata
from collections import Counter

ALGORITHM_VERSION = "monotonic-phrase-v1"
DEFAULT_CONFIG = {
    "max_phrase_tokens": 3,
    "max_cells": 250_000,
    "time_tolerance_seconds": 2.0,
    "max_alternative_edges": 3,
    "max_optimal_paths": 1_000_000,
}
_GAP_COST = 100
# Only unambiguous conventional expansions are correspondence aliases.  's and
# 'd are deliberately absent: their grammatical interpretation is context based.
_CONTRACTIONS = {
    "cant": ("can", "not"),
    "cannot": ("can", "not"),
    "wont": ("will", "not"),
    "dont": ("do", "not"),
    "doesnt": ("does", "not"),
    "didnt": ("did", "not"),
    "isnt": ("is", "not"),
    "arent": ("are", "not"),
    "wasnt": ("was", "not"),
    "werent": ("were", "not"),
    "havent": ("have", "not"),
    "hasnt": ("has", "not"),
    "hadnt": ("had", "not"),
    "couldnt": ("could", "not"),
    "wouldnt": ("would", "not"),
    "shouldnt": ("should", "not"),
    "mustnt": ("must", "not"),
    "im": ("i", "am"),
    "youre": ("you", "are"),
    "were": ("were",),  # Bare "were" must never expand to "we are".
    "theyre": ("they", "are"),
    "ive": ("i", "have"),
    "youve": ("you", "have"),
    "weve": ("we", "have"),
    "theyve": ("they", "have"),
    "ill": ("i", "will"),
    "youll": ("you", "will"),
    "well": ("well",),  # Bare "well" must never expand to "we will".
    "theyll": ("they", "will"),
    "hell": ("he", "will"),
    "shell": ("she", "will"),
    "itll": ("it", "will"),
}
_RANK = {
    "exact_lexical_agreement": 0,
    "tokenization_correspondence": 1,
    "contraction_correspondence": 2,
    "substitution": 3,
    "left_only": 4,
    "right_only": 5,
}


def _key(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFC", text).casefold() if char.isalnum())


def _lexical_key(text: str) -> str:
    return "".join(
        char if char != "’" else "'"
        for char in unicodedata.normalize("NFC", text).casefold()
        if char.isalnum() or char in "'’"
    )


def _config(config: dict | None) -> dict:
    result = dict(DEFAULT_CONFIG)
    if config:
        unknown = set(config) - set(result)
        if unknown:
            raise ValueError(f"Unknown alignment configuration: {sorted(unknown)}")
        result.update(config)
    for name, low, high in (
        ("max_phrase_tokens", 1, 5),
        ("max_cells", 1, 1_000_000),
        ("max_alternative_edges", 1, 10),
        ("max_optimal_paths", 1, 1_000_000_000),
    ):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer from {low} to {high}")
    value = result["time_tolerance_seconds"]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("time_tolerance_seconds must be finite and nonnegative")
    return result


def _validate(hypothesis: dict) -> list[dict]:
    if hypothesis.get("schema_version") != 1 or isinstance(hypothesis.get("schema_version"), bool):
        raise ValueError("Cross-model hypothesis schema version 1 is required")
    if hypothesis.get("kind") != "cross_model_hypothesis":
        raise ValueError("Alignment accepts media-derived cross-model hypotheses only")
    if not hypothesis.get("hypothesis_id") or not hypothesis.get("sample_id"):
        raise ValueError("Hypothesis and sample identities are required")
    identity = hypothesis.get("input_identity")
    required = {"audio_sha256", "media_sha256", "selected_stream_index", "source_offset_seconds"}
    if not isinstance(identity, dict) or not required.issubset(identity):
        raise ValueError("Exact audio, media, stream and timeline identities are required")
    if not identity["audio_sha256"] or not identity["media_sha256"]:
        raise ValueError("Exact audio and media hashes are required")
    text, tokens = hypothesis.get("canonical_text"), hypothesis.get("canonical_tokens")
    if not isinstance(text, str) or not isinstance(tokens, list):
        raise TypeError("Canonical text and ordered token evidence are required")
    previous_end, seen = 0, set()
    for index, token in enumerate(tokens):
        if token.get("index") != index or not token.get("token_id") or token["token_id"] in seen:
            raise ValueError("Token indices and identities must preserve unique recognition order")
        seen.add(token["token_id"])
        span = token.get("char_span")
        if (
            not isinstance(span, list)
            or len(span) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in span)
        ):
            raise ValueError("Tokens require original half-open character spans")
        start, end = span
        if (
            start < previous_end
            or not start < end <= len(text)
            or text[start:end] != token.get("text")
        ):
            raise ValueError("Token spans must exactly identify original canonical text")
        if any(char.isalnum() for char in text[previous_end:start]):
            raise ValueError("Canonical tokens must cover every lexical character")
        previous_end = end
        if not _key(token["text"]):
            raise ValueError("Canonical comparison tokens must contain lexical text")
        timing = token.get("timing")
        if not isinstance(timing, dict) or timing.get("kind") not in {
            "native_word",
            "adjusted_segment",
            "chunk_window",
            "unavailable",
        }:
            raise ValueError("Each token needs an explicit timing evidence kind")
        start, end = timing.get("start_seconds"), timing.get("end_seconds")
        if (start is None) != (end is None):
            raise ValueError("Temporal bounds must both be available or both unavailable")
        if start is not None and (
            any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
                for x in (start, end)
            )
            or start < 0
            or end < start
        ):
            raise ValueError("Temporal bounds must be finite and ordered")
        if timing["kind"] == "unavailable" and start is not None:
            raise ValueError("Unavailable timing cannot carry invented bounds")
        if timing["kind"] != "native_word" and timing.get("word_timestamps") is not None:
            raise ValueError("Coarse segment/chunk bounds cannot become word timestamps")
    if any(char.isalnum() for char in text[previous_end:]):
        raise ValueError("Canonical tokens must cover every lexical character")
    return tokens


def _expanded(token: dict) -> tuple[str, ...]:
    key = _key(token["text"])
    # Expansion requires an actual apostrophe, except the lexical form cannot.
    if "'" in token["text"] or "’" in token["text"] or key == "cannot":
        if key == "were":
            return ("we", "are")
        if key == "well":
            return ("we", "will")
        return _CONTRACTIONS.get(key, (_lexical_key(token["text"]),))
    return (_lexical_key(token["text"]),)


def _phrases(tokens: list[dict], maximum: int) -> dict[tuple[int, int], dict]:
    result = {}
    for start in range(len(tokens)):
        for length in range(1, min(maximum, len(tokens) - start) + 1):
            part = tokens[start : start + length]
            bounds = [
                token["timing"]
                for token in part
                if token["timing"].get("start_seconds") is not None
            ]
            # A partial bound cannot constrain the unbounded remainder of a phrase.
            timed = len(bounds) == len(part)
            result[start, length] = {
                "keys": tuple(_lexical_key(token["text"]) for token in part),
                "compact": "".join(_lexical_key(token["text"]) for token in part),
                "expanded": tuple(key for token in part for key in _expanded(token)),
                "start": min(bound["start_seconds"] for bound in bounds) if timed else None,
                "end": max(bound["end_seconds"] for bound in bounds) if timed else None,
                "kinds": sorted({token["timing"]["kind"] for token in part}),
            }
    return result


def _distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for index, char in enumerate(left, 1):
        current = [index]
        for position, other in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[position] + 1,
                    previous[position - 1] + (char != other),
                )
            )
        previous = current
    return previous[-1]


def _match(left: dict, right: dict, a: int, b: int, tolerance: float) -> tuple | None:
    if (
        left["start"] is not None
        and right["start"] is not None
        and max(left["start"], right["start"]) > min(left["end"], right["end"]) + tolerance
    ):
        return None
    grouping = 4 * (a + b - 2)
    if left["keys"] == right["keys"]:
        return grouping, "exact_lexical_agreement", 1.0
    if left["expanded"] == right["expanded"]:
        return 12 + grouping, "contraction_correspondence", 1.0
    if left["compact"] == right["compact"]:
        return 8 + grouping, "tokenization_correspondence", 1.0
    # Large lexical units remain explicit gaps rather than unbounded edit work.
    if max(len(left["compact"]), len(right["compact"])) > 120:
        return None
    # Keep exact edge anchors outside a proposed multi-token substitution.
    if (a != 1 or b != 1) and (
        left["keys"][0] == right["keys"][0] or left["keys"][-1] == right["keys"][-1]
    ):
        return None
    maximum = max(len(left["compact"]), len(right["compact"]), 1)
    if (a != 1 or b != 1) and abs(len(left["compact"]) - len(right["compact"])) / maximum > 0.4:
        return None
    distance = _distance(left["compact"], right["compact"])
    similarity = 1 - distance / maximum
    if (a != 1 or b != 1) and similarity < 0.6:
        return None
    cost = (70 + (110 * distance + maximum - 1) // maximum) * max(a, b) + grouping
    if cost >= _GAP_COST * (a + b):
        return None
    return cost, "substitution", round(similarity, 6)


def _side(hypothesis: dict, start: int, length: int) -> dict:
    tokens = hypothesis["canonical_tokens"][start : start + length]
    if not tokens:
        return {
            "token_ids": [],
            "token_range": [start, start],
            "text": "",
            "char_span": None,
            "evidence": [],
            "temporal_bounds": None,
        }
    span = [tokens[0]["char_span"][0], tokens[-1]["char_span"][1]]
    bounds = [
        token["timing"] for token in tokens if token["timing"].get("start_seconds") is not None
    ]
    return {
        "token_ids": [token["token_id"] for token in tokens],
        "token_range": [start, start + length],
        "text": hypothesis["canonical_text"][span[0] : span[1]],
        "char_span": span,
        "evidence": [
            {
                "token_id": token["token_id"],
                "sources": copy.deepcopy(token.get("sources", [])),
                "timing": copy.deepcopy(token["timing"]),
            }
            for token in tokens
        ],
        "temporal_bounds": {
            "start_seconds": min(bound["start_seconds"] for bound in bounds),
            "end_seconds": max(bound["end_seconds"] for bound in bounds),
            "kinds": sorted({bound["kind"] for bound in bounds}),
            "complete": len(bounds) == len(tokens),
            "scope": "union_of_supplied_bounds_not_word_alignment",
        }
        if bounds
        else None,
    }


def _seek(left: dict, right: dict, offset: float) -> dict | None:
    bounds = [
        side["temporal_bounds"] for side in (left, right) if side["temporal_bounds"] is not None
    ]
    if not bounds:
        return None
    start = min(bound["start_seconds"] for bound in bounds)
    end = max(bound["end_seconds"] for bound in bounds)
    return {
        "clip_start_seconds": start,
        "clip_end_seconds": end,
        "source_start_seconds": start + offset,
        "source_end_seconds": end + offset,
        "scope": "uncertain_union_for_audio_seeking_only",
    }


def _temporal_warnings(tokens: list[dict]) -> set[int]:
    warnings = set()
    for index in range(1, len(tokens)):
        previous, current = tokens[index - 1]["timing"], tokens[index]["timing"]
        if (
            previous["kind"] == current["kind"] == "native_word"
            and previous.get("start_seconds") is not None
            and current.get("start_seconds") is not None
            and current["start_seconds"] < previous["end_seconds"]
        ):
            warnings.update((index - 1, index))
    return warnings


def _region(
    left: dict,
    right: dict,
    i: int,
    j: int,
    edge: tuple,
    alternatives: list[tuple],
    optimal_paths: int,
    warnings: tuple[set, set],
) -> dict:
    a, b, relation, cost, similarity = edge
    left_side, right_side = _side(left, i - a, a), _side(right, j - b, b)
    uncertainty = []
    if relation in {"tokenization_correspondence", "contraction_correspondence"}:
        uncertainty.append("lexical_alias_not_semantic_equivalence")
    timings = [item["timing"] for side in (left_side, right_side) for item in side["evidence"]]
    if any(timing["kind"] != "native_word" for timing in timings):
        uncertainty.append("coarse_or_unavailable_timing_no_word_alignment")
    if alternatives or optimal_paths > 1:
        uncertainty.append("multiple_optimal_monotonic_paths")
    if any(index in warnings[0] for index in range(i - a, i)) or any(
        index in warnings[1] for index in range(j - b, j)
    ):
        uncertainty.append("native_timing_overlap_or_nonmonotonic_order")
    if relation == "substitution" and similarity < 0.35:
        uncertainty.append("weak_lexical_correspondence")
    for side in (left_side, right_side):
        if any(
            source.get("status") != "exact"
            for item in side["evidence"]
            for source in item["sources"]
        ):
            uncertainty.append("uncertain_canonical_to_raw_mapping")
            break
    actual_relation = "unresolved" if "weak_lexical_correspondence" in uncertainty else relation
    return {
        "relation": actual_relation,
        "proposed_relationship": relation,
        "left": left_side,
        "right": right_side,
        "local_integer_cost": cost,
        "lexical_similarity": similarity,
        "similarity_interpretation": "correspondence_evidence_only_not_correctness",
        "uncertainty": uncertainty,
        "alternative_predecessor_edges": [
            {
                "left_token_range": [i - item[0], i],
                "right_token_range": [j - item[1], j],
                "relationship": item[2],
                "local_integer_cost": item[3],
            }
            for item in alternatives
        ],
        "audio_seek_interval": _seek(
            left_side, right_side, left["input_identity"]["source_offset_seconds"]
        ),
        "evidence_layer": "canonical_hypotheses_with_raw_source_links",
        "origin_attribution": "not_applicable_agreement"
        if relation == "exact_lexical_agreement"
        else "unresolved_inspect_raw_and_ownership_evidence",
    }


def align_pair(left: dict, right: dict, *, config: dict | None = None) -> dict:
    """Return complete monotonic correspondence and explicit uncertainty, never a winner.

    Dynamic-programming cells and phrase widths are capped before expensive work.
    Recognizer text order is authoritative even when estimated times overlap.
    """
    settings = _config(config)
    left_tokens, right_tokens = _validate(left), _validate(right)
    if left["sample_id"] != right["sample_id"] or left["input_identity"] != right["input_identity"]:
        raise ValueError(
            "Cross-model correspondence requires exact sample and input identity matching"
        )
    if left["hypothesis_id"] == right["hypothesis_id"]:
        raise ValueError("A pair requires two distinct hypothesis identities")
    n, m = len(left_tokens), len(right_tokens)
    required_cells = (n + 1) * (m + 1)
    report = {
        "schema_version": 1,
        "kind": "cross_model_alignment",
        "algorithm_version": ALGORITHM_VERSION,
        "methodology": ALGORITHM_VERSION,
        "config": settings,
        "sample_id": left["sample_id"],
        "input_identity": copy.deepcopy(left["input_identity"]),
        "left_hypothesis_id": left["hypothesis_id"],
        "right_hypothesis_id": right["hypothesis_id"],
        "model_families": [left.get("model_family"), right.get("model_family")],
        "canonical_texts": {"left": left["canonical_text"], "right": right["canonical_text"]},
        "correlated_hypotheses": bool(
            left.get("model_family") and left.get("model_family") == right.get("model_family")
        ),
        "policy": {
            "references_used": False,
            "correctness_judgment": False,
            "winner_selection": False,
            "voting": False,
            "word_timestamps_generated": False,
        },
        "complexity": {
            "required_cells": required_cells,
            "maximum_cells": settings["max_cells"],
            "evaluated_phrase_pairs": 0,
            "temporally_pruned_phrase_pairs": 0,
        },
        "regions": [],
    }
    warnings = (_temporal_warnings(left_tokens), _temporal_warnings(right_tokens))
    if required_cells > settings["max_cells"]:
        region = _region(left, right, n, m, (n, m, "substitution", None, 0.0), [], 1, warnings)
        region.update(
            {
                "region_id": "r000000",
                "relation": "unresolved",
                "proposed_relationship": None,
                "uncertainty": ["dynamic_programming_cell_limit_exceeded"],
                "lexical_similarity": None,
            }
        )
        report.update(
            {
                "status": "bounded_unresolved",
                "regions": [region],
                "total_integer_cost": None,
                "optimal_path_count_capped": None,
                "disagreement_region_ids": ["r000000"],
                "relation_counts": {"unresolved": 1},
                "summary": {
                    "left_token_count": n,
                    "right_token_count": m,
                    "region_count": 1,
                    "disagreement_region_count": 1,
                    "unresolved_region_count": 1,
                },
                "limitations": [
                    "Cell limit exceeded: the complete pair is retained as unresolved without attempting alignment."
                ],
            }
        )
        return report
    width = settings["max_phrase_tokens"]
    left_phrases, right_phrases = _phrases(left_tokens, width), _phrases(right_tokens, width)
    infinity = (n + m + 1) * _GAP_COST
    costs = [[infinity] * (m + 1) for _ in range(n + 1)]
    paths = [[0] * (m + 1) for _ in range(n + 1)]
    chosen, tied = {}, {}
    costs[0][0], paths[0][0] = 0, 1
    for i in range(n + 1):
        for j in range(m + 1):
            if not i and not j:
                continue
            options = []
            if i:
                options.append((costs[i - 1][j] + _GAP_COST, (1, 0, "left_only", _GAP_COST, None)))
            if j:
                options.append((costs[i][j - 1] + _GAP_COST, (0, 1, "right_only", _GAP_COST, None)))
            for a in range(1, min(width, i) + 1):
                lpart = left_phrases[i - a, a]
                for b in range(1, min(width, j) + 1):
                    rpart = right_phrases[j - b, b]
                    report["complexity"]["evaluated_phrase_pairs"] += 1
                    if (
                        lpart["start"] is not None
                        and rpart["start"] is not None
                        and max(lpart["start"], rpart["start"])
                        > min(lpart["end"], rpart["end"]) + settings["time_tolerance_seconds"]
                    ):
                        report["complexity"]["temporally_pruned_phrase_pairs"] += 1
                        continue
                    match = _match(lpart, rpart, a, b, settings["time_tolerance_seconds"])
                    if match is not None:
                        cost, relation, similarity = match
                        options.append(
                            (costs[i - a][j - b] + cost, (a, b, relation, cost, similarity))
                        )
            best_cost = min(value[0] for value in options)
            best_edges = [edge for cost, edge in options if cost == best_cost]
            best_edges.sort(key=lambda edge: (_RANK[edge[2]], edge[0] + edge[1], edge[0], edge[1]))
            costs[i][j], chosen[i, j] = best_cost, best_edges[0]
            paths[i][j] = min(
                settings["max_optimal_paths"],
                sum(paths[i - edge[0]][j - edge[1]] for edge in best_edges),
            )
            if len(best_edges) > 1:
                tied[i, j] = best_edges[1 : settings["max_alternative_edges"] + 1]
    i, j, regions = n, m, []
    while i or j:
        edge = chosen[i, j]
        regions.append(
            _region(left, right, i, j, edge, tied.get((i, j), []), paths[i][j], warnings)
        )
        i, j = i - edge[0], j - edge[1]
    regions.reverse()
    for index, region in enumerate(regions):
        region["region_id"] = f"r{index:06d}"
    counts = Counter(region["relation"] for region in regions)
    report.update(
        {
            "status": "complete",
            "regions": regions,
            "disagreement_region_ids": [
                region["region_id"]
                for region in regions
                if region["relation"] != "exact_lexical_agreement"
            ],
            "relation_counts": dict(sorted(counts.items())),
            "summary": {
                "left_token_count": n,
                "right_token_count": m,
                "region_count": len(regions),
                "disagreement_region_count": sum(
                    value for key, value in counts.items() if key != "exact_lexical_agreement"
                ),
                "unresolved_region_count": counts.get("unresolved", 0),
            },
            "total_integer_cost": costs[n][m],
            "optimal_path_count_capped": paths[n][m],
            "optimal_path_count_cap": settings["max_optimal_paths"],
            "limitations": [
                "A deterministic path is a display correspondence, not a preferred transcript.",
                "Alternative predecessor edges are bounded examples, not an exhaustive alignment lattice.",
                "Monotonic text order cannot resolve crossing turns or simultaneous speakers.",
                "Coarse chunk/adjusted-segment bounds do not locate individual words.",
                "Canonical gaps do not establish omitted speech or identify a reconstruction failure.",
                "Temporal tolerance and lexical aliases are fixed synthetic design choices, not reference-tuned parameters.",
            ],
        }
    )
    return report
