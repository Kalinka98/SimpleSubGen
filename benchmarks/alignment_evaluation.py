"""Evaluate saved word links against separately frozen, local AI judgments."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .alignment_pilot import METHODS, _directory, _manifest, _read_report
from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _words(text: str) -> list[dict]:
    return [
        {"word_index": i, "char_span": list(match.span()), "text": match.group()}
        for i, match in enumerate(re.finditer(r"\S+", text))
    ]


def _integer_span(value: object) -> bool:
    return isinstance(value, list) and len(value) == 2 and all(type(i) is int for i in value)


def _indices(value: object, allowed: set[int], name: str) -> set[int]:
    _require(isinstance(value, list), f"{name} must be a list")
    _require(all(type(i) is int and i in allowed for i in value), f"Invalid {name}")
    _require(len(set(value)) == len(value), f"Duplicate {name}")
    return set(value)


def _manifest_files(directory: Path, files: dict[str, str]) -> None:
    _require(isinstance(files, dict) and bool(files), "Invalid artifact manifest files")
    for name, digest in files.items():
        _require(isinstance(name, str) and not Path(name).is_absolute(), "Unsafe manifest path")
        path = (directory / name).resolve(strict=True)
        _require(path.is_relative_to(directory), "Manifest path escapes artifact directory")
        _require(path.is_file() and sha256_file(path) == digest, "Artifact manifest hash mismatch")
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    _require(actual == set(files) | {"manifest.json"}, "Artifact manifest file set mismatch")


def _read_judgments(path: Path) -> tuple[dict, dict]:
    report = read_json(path)
    manifest = read_json(path.parent / "manifest.json")
    _require(
        report.get("kind") == "independent_ai_text_alignment_judgments"
        and report.get("status") == "frozen_before_alignment_execution"
        and manifest.get("kind") == "frozen_alignment_judgment_manifest"
        and manifest.get("status") == report["status"],
        "Expected frozen independent alignment judgments",
    )
    entries = manifest.get("files")
    _require(isinstance(entries, list), "Invalid judgment manifest files")
    files = {}
    for entry in entries:
        name = entry["path"]
        _require(name not in files, "Duplicate judgment manifest path")
        files[name] = entry["sha256"]
        candidate = (path.parent / name).resolve(strict=True)
        _require(candidate.is_relative_to(path.parent), "Judgment artifact path escapes directory")
        _require(candidate.stat().st_size == entry["size_bytes"], "Judgment artifact size mismatch")
    _require(path.name in files, "Judgment report missing from manifest")
    _manifest_files(path.parent, files)
    for key in ("input_packet", "case_hashes", "counts"):
        _require(manifest.get(key) == report.get(key), f"Judgment manifest {key} mismatch")
    return report, manifest


def _case_hash(pair: dict) -> dict:
    case = {key: pair[key] for key in ("pair_id", "source_text", "target_text")}
    return {
        "pair_id": pair["pair_id"],
        "sample_id": pair["sample_id"],
        "unit_id": pair["unit_id"],
        "source_sha256": _digest(pair["source_text"]),
        "target_sha256": _digest(pair["target_text"]),
        "case_sha256": _digest(
            json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        ),
        "source_char_count": len(pair["source_text"]),
        "target_char_count": len(pair["target_text"]),
    }


def _judgment_counts(regions: list[dict]) -> dict:
    counts = {
        "regions": len(regions),
        "scenes": len({r["sample_id"] for r in regions}),
        "pairs": len({r["pair_id"] for r in regions}),
        "sure_links": sum(len(r["sure_links"]) for r in regions),
        "possible_links": sum(len(r["possible_links"]) for r in regions),
        "eligible_local_word_pairs": sum(r["eligible_pair_count"] for r in regions),
    }
    for side in ("source", "target"):
        counts[side + "_null_words"] = sum(len(r[side + "_null_word_indices"]) for r in regions)
        for category in ("uncertain", "punctuation"):
            counts[side + "_" + category + "_excluded_words"] = sum(
                len(r[category + "_" + side + "_word_indices"]) for r in regions
            )
        counts["scored_" + side + "_words"] = sum(
            len(r["scored_" + side + "_word_indices"]) for r in regions
        )
    return counts


def _validate_link(
    link: dict, words: dict[str, list[dict]], text_required: bool
) -> tuple[int, int]:
    result = []
    for side in ("source", "target"):
        index = link.get(side + "_word_index")
        _require(type(index) is int and 0 <= index < len(words[side]), "Invalid link word index")
        word = words[side][index]
        span = link.get(side + "_char_span")
        _require(_integer_span(span) and span == word["char_span"], "Link character span mismatch")
        if text_required or side + "_text" in link:
            _require(link.get(side + "_text") == word["text"], "Link copied text mismatch")
        result.append(index)
    return tuple(result)


def _validate_region(region: dict, pair: dict, words: dict[str, list[dict]]) -> dict:
    _require(region.get("closed_world") is True, "Only explicit closed-world regions are scored")
    _require(
        all(region.get(key) == pair[key] for key in ("pair_id", "sample_id", "unit_id")),
        "Region pair identity mismatch",
    )
    scopes, nulls, excluded = {}, {}, {}
    for side in ("source", "target"):
        text = pair[side + "_text"]
        span = region.get(side + "_region_char_span")
        _require(
            isinstance(span, list)
            and len(span) == 2
            and all(type(i) is int for i in span)
            and 0 <= span[0] < span[1] <= len(text),
            "Invalid region character span",
        )
        _require(
            text[span[0] : span[1]] == region.get(side + "_text"), "Region copied text mismatch"
        )
        inside = [w for w in words[side] if span[0] <= w["char_span"][0] < span[1]]
        _require(
            bool(inside) and span == [inside[0]["char_span"][0], inside[-1]["char_span"][1]],
            "Region boundaries must be exact complete word bounds",
        )
        stated = region.get(side + "_words")
        _require(
            isinstance(stated, list) and len(stated) == len(inside), "Region word scope mismatch"
        )
        for actual, labeled in zip(inside, stated, strict=True):
            _require(
                type(labeled.get("word_index")) is int
                and _integer_span(labeled.get("char_span"))
                and all(
                    labeled.get(key) == actual[key] for key in ("word_index", "text", "char_span")
                ),
                "Labeled word index/text/span mismatch",
            )
        all_indices = {w["word_index"] for w in inside}
        scopes[side] = _indices(
            region.get("scored_" + side + "_word_indices"), all_indices, "scored words"
        )
        nulls[side] = _indices(region.get(side + "_null_word_indices"), all_indices, "null words")
        excluded[side] = _indices(
            region.get("excluded_" + side + "_word_indices"), all_indices, "excluded words"
        )
        uncertain = _indices(
            region.get("uncertain_" + side + "_word_indices"), all_indices, "uncertain words"
        )
        punctuation = _indices(
            region.get("punctuation_" + side + "_word_indices"), all_indices, "punctuation words"
        )
        _require(
            not uncertain & punctuation and excluded[side] == uncertain | punctuation,
            "Exclusion categories mismatch",
        )
        _require(
            scopes[side] == all_indices - excluded[side], "Scored word scope excludes wrong words"
        )
        _require(nulls[side] <= scopes[side], "Null words must be inside scored scope")
        for word in stated:
            index = word["word_index"]
            expected = (
                "excluded_uncertain"
                if index in uncertain
                else "excluded_punctuation"
                if index in punctuation
                else "null"
                if index in nulls[side]
                else "linked"
            )
            _require(word.get("status") == expected, "Labeled word status mismatch")
    links = {}
    for name in ("sure_links", "possible_links"):
        items = region.get(name)
        _require(isinstance(items, list), "Judgment links must be lists")
        links[name] = {_validate_link(link, words, True) for link in items}
        _require(len(links[name]) == len(items), "Duplicate judgment link")
        _require(
            all(i in scopes["source"] and j in scopes["target"] for i, j in links[name]),
            "Judgment link outside scored scope",
        )
    sure, possible = links["sure_links"], links["possible_links"]
    _require(not sure & possible, "Sure and possible links must be disjoint")
    for side, offset in (("source", 0), ("target", 1)):
        linked = {link[offset] for link in sure | possible}
        _require(
            not linked & nulls[side] and linked | nulls[side] == scopes[side],
            "Every scored word must be linked or explicitly null",
        )
    eligible = {(i, j) for i in scopes["source"] for j in scopes["target"]}
    _require(region.get("eligible_pair_count") == len(eligible), "Eligible pair count mismatch")
    return {
        "raw": region,
        "sure": sure,
        "acceptable": sure | possible,
        "scopes": scopes,
        "nulls": nulls,
        "excluded": excluded,
        "eligible": eligible,
    }


def _bound_data(alignment_path: Path, judgments_path: Path) -> tuple[dict, dict, dict, list[dict]]:
    alignment = _read_report(alignment_path, "multilingual_alignment_pilot")
    _require(alignment.get("status") == "complete", "Expected completed alignment report")
    alignment_manifest = read_json(alignment_path.parent / "manifest.json")
    _require(
        alignment_manifest.get("kind") == "alignment_experiment_manifest",
        "Invalid alignment manifest",
    )
    alignment_files = dict(alignment_manifest["files"])
    for name in ("alignment_pilot.py", "multilingual_alignment.py"):
        snapshot = "runtime-sources/" + name
        if (alignment_path.parent / snapshot).exists():
            digest = alignment.get("implementation_sha256", {}).get(name)
            _require(isinstance(digest, str), "Runtime source snapshot lacks report hash binding")
            if snapshot in alignment_files:
                _require(
                    alignment_files[snapshot] == digest, "Runtime source snapshot hash mismatch"
                )
            alignment_files[snapshot] = digest
    _manifest_files(alignment_path.parent, alignment_files)
    _require(
        alignment_manifest.get("inputs", {}).get("inputs") == alignment["inputs"],
        "Alignment manifest input identity mismatch",
    )
    judgments, _ = _read_judgments(judgments_path)
    identity = alignment["inputs"]
    packet_path = Path(identity["path"]).resolve(strict=True)
    actual_identity = file_identity(packet_path)
    _require(actual_identity == identity, "Frozen alignment input packet identity changed")
    label_identity = judgments["input_packet"]
    label_packet_path = Path(label_identity["path"])
    same_path = (
        label_packet_path.resolve() == packet_path
        if label_packet_path.is_absolute()
        else any(
            (parent / label_packet_path).resolve() == packet_path for parent in packet_path.parents
        )
    )
    _require(
        same_path
        and all(label_identity.get(key) == identity[key] for key in ("sha256", "size_bytes")),
        "Judgments and alignment input packet identity mismatch",
    )
    packet = read_json(packet_path)
    _require(
        packet.get("kind") == "multilingual_alignment_inputs", "Invalid alignment input packet"
    )
    pairs = {pair["pair_id"]: pair for pair in packet["pairs"]}
    aligned = {pair["pair_id"]: pair for pair in alignment["pairs"]}
    _require(
        len(pairs) == len(packet["pairs"]) and len(aligned) == len(alignment["pairs"]),
        "Duplicate input pair identity",
    )
    _require(set(pairs) == set(aligned), "Alignment/input pair set mismatch")
    _require(
        judgments["case_hashes"] == [_case_hash(pair) for pair in packet["pairs"]],
        "Judgment packet case/source/target hash mismatch",
    )
    wordsets = {}
    for pair_id, pair in pairs.items():
        saved = aligned[pair_id]
        _require(
            all(saved.get(key) == value for key, value in pair.items()),
            "Frozen pair content changed",
        )
        wordsets[pair_id] = {side: _words(pair[side + "_text"]) for side in ("source", "target")}
        evidence = saved["evidence"]
        _require(
            evidence.get("input_identity")
            == {
                "source_utf8_sha256": _digest(pair["source_text"]),
                "target_utf8_sha256": _digest(pair["target_text"]),
                "source_characters": len(pair["source_text"]),
                "target_characters": len(pair["target_text"]),
            },
            "Alignment evidence input identity mismatch",
        )
        for side in ("source", "target"):
            text = pair[side + "_text"]
            tokenization = evidence["tokenization"][side]
            _require(
                tokenization.get("text") == text
                and tokenization.get("utf8_sha256") == _digest(text),
                "Alignment tokenization text identity mismatch",
            )
            actual = [
                {"word_index": w["index"], "char_span": w["char_span"], "text": w["text"]}
                for w in tokenization["words"]
            ]
            _require(
                all(type(w["word_index"]) is int and _integer_span(w["char_span"]) for w in actual)
                and actual == wordsets[pair_id][side],
                "Alignment word tokenization mismatch",
            )
        _require(set(evidence["methods"]) == set(METHODS), "Expected both frozen alignment methods")
        for method in METHODS:
            for link in evidence["methods"][method]["word_links"]:
                _validate_link(link, wordsets[pair_id], False)
    regions = []
    seen = set()
    for region in judgments["regions"]:
        _require(region["region_id"] not in seen, "Duplicate region identifier")
        seen.add(region["region_id"])
        _require(region["pair_id"] in pairs, "Unknown judgment pair")
        regions.append(
            _validate_region(region, pairs[region["pair_id"]], wordsets[region["pair_id"]])
        )
    _require(bool(regions), "At least one adjudicated region is required")
    _require(
        judgments["counts"] == _judgment_counts(judgments["regions"]),
        "Judgment annotation counts mismatch",
    )
    for region in regions:
        for other in regions:
            if region["raw"]["pair_id"] == other["raw"]["pair_id"]:
                _require(
                    not (region["acceptable"] & other["eligible"] - other["acceptable"]),
                    "Conflicting judgments in overlapping regions",
                )
    return alignment, judgments, wordsets, regions


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _metrics(predicted: set, sure: set, acceptable: set) -> dict:
    correct, recovered = len(predicted & acceptable), len(predicted & sure)
    denominator = len(predicted) + len(sure)
    return {
        "predicted_links": len(predicted),
        "sure_links": len(sure),
        "possible_only_links": len(acceptable - sure),
        "acceptable_links": len(acceptable),
        "predicted_acceptable_links": correct,
        "recovered_sure_links": recovered,
        "false_correspondences": len(predicted - acceptable),
        "missed_sure_links": len(sure - predicted),
        "precision": _fraction(correct, len(predicted)),
        "recall": _fraction(recovered, len(sure)),
        "alignment_error_rate": 1 - (correct + recovered) / denominator if denominator else None,
    }


def _evidence(key: tuple[str, int, int], words: dict, memberships: list[dict]) -> dict:
    pair_id, i, j = key
    return {
        "pair_id": pair_id,
        "source_word_index": i,
        "target_word_index": j,
        "source_char_span": words[pair_id]["source"][i]["char_span"],
        "target_char_span": words[pair_id]["target"][j]["char_span"],
        "source_text": words[pair_id]["source"][i]["text"],
        "target_text": words[pair_id]["target"][j]["text"],
        "region_ids": [r["raw"]["region_id"] for r in memberships],
        "source_explicit_null": any(i in r["nulls"]["source"] for r in memberships),
        "target_explicit_null": any(j in r["nulls"]["target"] for r in memberships),
    }


def _coverage(predictions: set, scopes: dict[str, set]) -> dict:
    result = {}
    for side, offset in (("source", -2), ("target", -1)):
        # Works with either local (i,j) or corpus (pair,i,j) keys.
        linked = (
            {(p[0], p[offset]) for p in predictions}
            if predictions and len(next(iter(predictions))) == 3
            else {p[offset] for p in predictions}
        )
        result[side + "_scope_words"] = len(scopes[side])
        result[side + "_linked_scope_words"] = len(linked & scopes[side])
        result[side + "_word_coverage"] = _fraction(len(linked & scopes[side]), len(scopes[side]))
    return result


def evaluate_alignment(alignment_report: Path, judgments: Path, output_root: Path) -> Path:
    """Score exact saved predictions without loading a model or changing any labels."""
    alignment_report, judgments = (p.resolve(strict=True) for p in (alignment_report, judgments))
    output_root = output_root.resolve()
    _require(
        not any(output_root.is_relative_to(p.parent) for p in (alignment_report, judgments)),
        "Evaluation output must be outside frozen input artifact directories",
    )
    alignment, labels, words, regions = _bound_data(alignment_report, judgments)
    eligible, sure, acceptable = set(), set(), set()
    scopes = {side: set() for side in ("source", "target")}
    all_words = {
        side: {(pid, w["word_index"]) for pid, sides in words.items() for w in sides[side]}
        for side in ("source", "target")
    }
    for region in regions:
        pid = region["raw"]["pair_id"]
        for name, destination in (
            ("eligible", eligible),
            ("sure", sure),
            ("acceptable", acceptable),
        ):
            destination.update((pid, i, j) for i, j in region[name])
        for side, destination in scopes.items():
            destination.update((pid, index) for index in region["scopes"][side])
    methods, per_region = {}, []
    for method in METHODS:
        full = {
            (pair["pair_id"], link["source_word_index"], link["target_word_index"])
            for pair in alignment["pairs"]
            for link in pair["evidence"]["methods"][method]["word_links"]
        }
        scored = full & eligible
        false = scored - acceptable
        false_evidence = [
            _evidence(
                key,
                words,
                [r for r in regions if r["raw"]["pair_id"] == key[0] and key[1:] in r["eligible"]],
            )
            for key in sorted(false)
        ]
        methods[method] = {
            "corpus": _metrics(scored, sure, acceptable),
            "adjudicated_scope_coverage": _coverage(scored, scopes),
            "full_packet_algorithm_coverage": {
                **_coverage(full, all_words),
                "predicted_links": len(full),
            },
            "unscored_prediction_count": len(full - eligible),
            "false_correspondence_evidence": false_evidence,
            "explicit_null_diagnostics": {
                "false_links_touching_source_null": sum(
                    e["source_explicit_null"] for e in false_evidence
                ),
                "false_links_touching_target_null": sum(
                    e["target_explicit_null"] for e in false_evidence
                ),
                "false_links_touching_either_null": sum(
                    e["source_explicit_null"] or e["target_explicit_null"] for e in false_evidence
                ),
            },
        }
        for region in regions:
            pid = region["raw"]["pair_id"]
            pair_predictions = {(i, j) for p, i, j in full if p == pid}
            predicted = pair_predictions & region["eligible"]
            false_local = predicted - region["acceptable"]
            per_region.append(
                {
                    "region_id": region["raw"]["region_id"],
                    "pair_id": pid,
                    "method": method,
                    **_metrics(predicted, region["sure"], region["acceptable"]),
                    "coverage": _coverage(predicted, region["scopes"]),
                    "eligible_word_pairs": len(region["eligible"]),
                    "unscored_pair_prediction_count": len(pair_predictions - region["eligible"]),
                    "false_correspondence_evidence": [
                        _evidence((pid, i, j), words, [region]) for i, j in sorted(false_local)
                    ],
                }
            )
    report = {
        "schema_version": 1,
        "kind": "multilingual_alignment_evaluation",
        "status": "complete",
        "created_at": utc_now(),
        "inputs": {
            "alignment_report": file_identity(alignment_report),
            "alignment_manifest": file_identity(alignment_report.parent / "manifest.json"),
            "judgments": file_identity(judgments),
            "judgment_manifest": file_identity(judgments.parent / "manifest.json"),
            "input_packet": alignment["inputs"],
        },
        "implementation_sha256": sha256_file(Path(__file__)),
        "annotation_provenance": labels["annotation_method"],
        "judgment_status": labels["status"],
        "independence_chronology": (
            "Judgments were generated independently in parallel with an initial blinded alignment "
            "run and frozen before the final guarded replay and evaluation. The initial run began "
            "before label freeze. The annotator did not inspect initial results or alignment code, "
            "and no parameters were fitted to the judgments. This chronology is supplied by the "
            "experiment coordinator; the preserved label status must not be interpreted as "
            "proof that labels predated the initial run."
        ),
        "scope": {
            "regions": len(regions),
            "pairs": len({r["raw"]["pair_id"] for r in regions}),
            "scenes": len({r["raw"]["sample_id"] for r in regions}),
            "unique_eligible_word_pairs": len(eligible),
            **{side + "_scored_words": len(scopes[side]) for side in scopes},
            **{side + "_packet_words": len(all_words[side]) for side in scopes},
            **{
                side + "_scope_fraction_of_packet": _fraction(
                    len(scopes[side]), len(all_words[side])
                )
                for side in scopes
            },
        },
        "formulas": {
            "precision": "|P intersect (S union possible)| / |P|",
            "recall": "|P intersect S| / |S|",
            "alignment_error_rate": "1 - (|P intersect S| + |P intersect (S union possible)|) / (|P| + |S|)",
            "undefined_denominator": "null",
            "corpus_aggregation": "Unique (pair_id, source_word_index, target_word_index); overlapping or repeated regions do not multiply counts.",
            "scope": "Both endpoints must belong to the scored word sets of the same region. All other predictions are unscored, including excluded words and cross-region links.",
            "coverage": "Fraction of word scope touched by a prediction, including false links; full-packet algorithm coverage is separate from adjudicated-scope coverage.",
        },
        "methods": methods,
        "regions": per_region,
        "limitations": [
            "AI-only text judgments; no manual/audio annotation, independent human rater, inter-rater agreement, or calibrated ground truth.",
            "Purposively selected local development-scene regions are a small biased sample; scores do not estimate whole-packet correspondence accuracy.",
            "Grammar-only realization and ambiguous phrase exclusions follow the frozen annotation convention and can differ from other schemes.",
            "Alignment correspondence metrics do not measure translation quality; generated text, labels, alignment and draft algorithms were not corrected or tuned.",
            "No winner, model inference, reference Bulgarian text, holdout access, or GPU work is part of this evaluation.",
        ],
    }
    destination = _directory(output_root, "alignment-evaluation-")
    write_json(destination / "report.json", report)
    lines = [
        "# Frozen local alignment evaluation",
        "",
        report["annotation_provenance"],
        "",
        report["independence_chronology"],
        "",
        (
            "Small biased AI-only local sample; no independent human rater or calibrated truth. "
            "These are correspondence scores, not translation quality or a system ranking."
        ),
        "",
        "| Method | Scored links | Precision | Sure recall | AER | Unscored packet links |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        result = methods[method]
        metric = result["corpus"]
        lines.append(
            f"| {method} | {metric['predicted_links']} | {metric['precision']} | {metric['recall']} | {metric['alignment_error_rate']} | {result['unscored_prediction_count']} |"
        )
    lines.extend(
        [
            "",
            (
                "Corpus counts deduplicate exact word pairs across regions. Both endpoints must be "
                "inside one region’s scored word scope. Excluded and cross-boundary predictions are "
                "unscored. Precision accepts sure or possible links; recall requires sure links. "
                "Undefined denominators are null."
            ),
            "",
            (
                "Full per-region metrics, source/target scope "
                "coverage, separate full-packet algorithm coverage, explicit null diagnostics and "
                "copied false-correspondence evidence are in report.json."
            ),
            "",
        ]
    )
    lines.extend(report["limitations"])
    write_text(destination / "report.md", "\n".join(lines) + "\n")
    _manifest(destination, report["inputs"])
    for path in destination.iterdir():
        path.chmod(0o444)
    destination.chmod(0o555)
    return destination
