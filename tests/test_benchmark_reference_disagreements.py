"""Retrospective reference analysis must not mutate or rerun correspondence."""

import copy
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.artifacts import read_json, sha256_file, write_json
from benchmarks.reference_disagreements import (
    CATEGORIES,
    CONDITIONS,
    FAMILIES,
    _candidate_units,
    _lexical_mapping_audit,
    _mapped_span,
    _phrase_gaps,
    _queues,
    _repetitions,
    analyze_disagreements,
    classify_group,
    lexical_trace,
    strict_groups,
)


def evidence(text, condition, identity):
    tokens, offset = [], 0
    for index, word in enumerate(text.split()):
        start = text.index(word, offset)
        offset = start + len(word)
        tokens.append({
            "token_id": f"t{index:06d}", "text": word, "char_span": [start, offset],
            "sources": [{"json_pointer": f"/raw/words/{index}", "ownership_decision": {"selected": True}}],
        })
    return {
        "schema_version": 1, "kind": "cross_model_hypothesis", "sample_id": "scene-01",
        "condition": condition, "hypothesis_id": condition, "model_family": FAMILIES[condition],
        "canonical_text": text, "canonical_tokens": tokens,
        "input_identity": identity, "source_identity": {"transcript_sha256": "candidate-sha", "manifest_sha256": "manifest-sha"},
    }


def pair(left, right, relation="exact_lexical_agreement"):
    def side(item, index):
        token = item["canonical_tokens"][index]
        return {"text": token["text"], "token_range": [index, index + 1], "char_span": token["char_span"]}

    return {
        "schema_version": 1, "kind": "cross_model_alignment", "sample_id": "scene-01",
        "left_hypothesis_id": left["hypothesis_id"], "right_hypothesis_id": right["hypothesis_id"],
        "input_identity": left["input_identity"],
        "canonical_texts": {"left": left["canonical_text"], "right": right["canonical_text"]},
        "correlated_hypotheses": FAMILIES[left["condition"]] == FAMILIES[right["condition"]],
        "regions": [{
            "region_id": f"r{index:06d}", "relation": relation,
            "left": side(left, index), "right": side(right, index),
            "audio_seek_interval": None, "origin_attribution": "unresolved_inspect_raw_and_ownership_evidence",
            "within_model_evidence": {"raw_pointer": "/raw/words", "ownership_decision": {"selected": True}},
        } for index in range(len(left["canonical_tokens"]))],
    }


def fixture(root):
    frozen, references = root / "frozen", root / "references"
    frozen.mkdir()
    identity = {"audio_sha256": "a" * 64, "media_sha256": "m" * 64, "selected_stream_index": 2, "source_offset_seconds": 100}
    hypotheses = {condition: evidence("We saw Helly", condition, identity) for condition in CONDITIONS}
    records, pair_records = [], []
    for condition, item in hypotheses.items():
        path = frozen / f"{condition}.json"
        write_json(path, item)
        records.append({"label": condition, "path": path.name, "sha256": sha256_file(path)})
    for left, right in itertools.combinations(CONDITIONS, 2):
        path = frozen / f"{left}--{right}.json"
        write_json(path, pair(hypotheses[left], hypotheses[right]))
        pair_records.append({"label": f"{left}--{right}", "path": path.name, "sha256": sha256_file(path)})
    report = frozen / "report.json"
    write_json(report, {
        "schema_version": 1, "kind": "cross_model_analysis",
        "samples": [{"sample_id": "scene-01", "status": "complete", "hypotheses": records, "pairs": pair_records}],
    })
    reference = references / "reviewed.json"
    write_json(reference, {
        "schema_version": 1, "kind": "reference", "language": "en", "quality_tier": "human_reviewed_subtitle",
        "input_identity": {"audio_sha256": identity["audio_sha256"]},
        "segments": [{"start": 1, "end": 5, "text": "We saw Helly"}],
    })
    selection = root / "selection.json"
    write_json(selection, {"schema_version": 1, "kind": "asr_selection", "samples": [{
        "sample_id": "scene-01", "split": "development", "audio_sha256": identity["audio_sha256"],
        "audio_stream": identity["selected_stream_index"], "start_seconds": identity["source_offset_seconds"],
        "media_identity": {"sha256": identity["media_sha256"]},
        "reference_path": str(reference), "reference_sha256": sha256_file(reference),
        "reference_quality_tier": "human_reviewed_subtitle",
    }, {"sample_id": "black-mirror-01", "split": "holdout", "reservation_only": True, "reference_path": str(root / "forbidden-holdout.json")}]})
    return report, selection


class LexicalTraceTests(unittest.TestCase):
    def test_repeated_words_keep_all_optimal_mappings(self):
        trace = lexical_trace(["go", "go"], ["go"])
        self.assertEqual(trace["distance"], 1)
        self.assertEqual(trace["hypothesis_to_reference"], [[0, 1]])
        self.assertEqual(trace["reference_to_hypothesis"], [[None, 0], [None, 0]])

    def test_remote_tie_does_not_erase_unique_local_mapping(self):
        trace = lexical_trace(["go", "go", "home"], ["go", "home"])
        self.assertEqual(trace["hypothesis_to_reference"], [[0, 1], [2]])
        self.assertEqual(_mapped_span([1, 2], [[0, 1], [1, 2]], trace)["reference_unit_range"], [2, 3])

    def test_unique_missing_phrase_and_insertion_are_distinct(self):
        trace = lexical_trace(["we", "saw", "red", "car"], ["we", "saw", "car"])
        self.assertIn([None], trace["reference_to_hypothesis"])
        trace = lexical_trace(["we", "saw", "car"], ["we", "saw", "car", "today"])
        self.assertIn([None], trace["hypothesis_to_reference"])

    def test_trace_bound_is_explicit_not_silent_truncation(self):
        self.assertEqual(lexical_trace(["x"] * 4, ["x"] * 4, max_cells=10)["status"], "unavailable")

    def test_contraction_and_punctuation_use_existing_normalizer(self):
        item = evidence("We can't, can't leave.", CONDITIONS[0], {})
        words, spans = _candidate_units(item)
        self.assertEqual(words, ["we", "can", "t", "can", "t", "leave"])
        self.assertEqual(spans, [[0, 1], [1, 3], [3, 5], [5, 6]])
        self.assertEqual(item["canonical_text"], "We can't, can't leave.")

    def test_currency_symbol_outside_frozen_word_token_is_preserved(self):
        item = evidence("Give $50 today.", CONDITIONS[0], {})
        item["canonical_tokens"][1].update(text="50", char_span=[6, 8])
        words, spans = _candidate_units(item)
        self.assertEqual(words, ["give", "$50", "today"])
        self.assertEqual(spans, [[0, 1], [1, 2], [2, 3]])
        audit = _lexical_mapping_audit(item)
        self.assertEqual(audit["irregular_units"][0]["raw_text"], "$50")
        self.assertEqual(audit["irregular_units"][0]["status"], "lexical_unit_extends_word_tokens")
        self.assertEqual(item["canonical_tokens"][1]["text"], "50")

    def test_shared_symbol_lexical_unit_cannot_be_duplicate_partial_spans(self):
        item = evidence("A+B", CONDITIONS[0], {})
        item["canonical_tokens"] = [{"text": "A", "token_id": "a", "char_span": [0, 1]}, {"text": "B", "token_id": "b", "char_span": [2, 3]}]
        words, spans = _candidate_units(item)
        trace = lexical_trace(words, words)
        self.assertEqual(_mapped_span([0, 1], spans, trace)["reason"], "lexical_unit_crosses_frozen_word_token_boundary")
        self.assertEqual(_mapped_span([0, 2], spans, trace)["reference_unit_range"], [0, 1])

    def test_standalone_symbols_remain_in_full_trace_and_audit(self):
        item = evidence("pay $ $ now", CONDITIONS[0], {})
        item["canonical_tokens"] = [item["canonical_tokens"][0], item["canonical_tokens"][-1]]
        words, _ = _candidate_units(item)
        self.assertEqual(words, ["pay", "$", "$", "now"])
        self.assertEqual(len(_lexical_mapping_audit(item)["irregular_units"]), 2)
        self.assertEqual(_repetitions(item)[0]["token_ids"], [])


class GroupTests(unittest.TestCase):
    def setUp(self):
        self.evidence = {condition: evidence("We saw Helly", condition, {}) for condition in CONDITIONS}
        self.pairs = {f"{a}--{b}": pair(self.evidence[a], self.evidence[b]) for a, b in itertools.combinations(CONDITIONS, 2)}

    def classify(self, target="Helly", texts=None):
        source = copy.deepcopy(self.evidence)
        if texts:
            source.update({condition: evidence(text, condition, {}) for condition, text in texts.items()})
        group = {"group_id": "g", "token_ranges": {condition: [2, 3] for condition in CONDITIONS}}
        reference = ["we", "saw", target.casefold()]
        traces, spans = {}, {}
        for condition, item in source.items():
            words, spans[condition] = _candidate_units(item)
            traces[condition] = lexical_trace(reference, words)
        refs = [{"text": text, "cue_id": "cue", "boundary_uncertainty": False, "annotation_scope_uncertainty": False} for text in reference]
        return classify_group(group, source, traces, spans, reference, refs)

    def test_every_cross_pair_must_confirm_same_spans(self):
        groups, rejected = strict_groups(self.pairs)
        self.assertEqual(len(groups), 3)
        self.assertFalse(rejected)
        self.pairs["parakeet-silence-midpoint--qwen-asr-control"]["regions"][1]["relation"] = "unresolved"
        groups, rejected = strict_groups(self.pairs)
        self.assertEqual(len(groups), 2)
        self.assertEqual(rejected["cross_pair_inconsistency_or_grouping_difference"], 1)

    def test_no_transitive_forcing_of_grouping_differences(self):
        region = self.pairs["parakeet-control--qwen-asr-control"]["regions"][1]
        region["right"]["token_range"] = [1, 3]
        groups, _ = strict_groups(self.pairs)
        self.assertEqual([group["token_ranges"][CONDITIONS[0]] for group in groups], [[0, 1], [2, 3]])

    def test_six_consistent_chosen_paths_do_not_resolve_saved_ties(self):
        for item in self.pairs.values():
            item["regions"][1]["uncertainty"] = ["multiple_optimal_monotonic_paths"]
        groups, rejected = strict_groups(self.pairs)
        self.assertEqual(len(groups), 2)
        self.assertEqual(rejected["anchor_discrete_alignment_ambiguity"], 1)

    def test_alternative_predecessor_and_native_overlap_stay_ambiguous(self):
        item = self.pairs["parakeet-control--parakeet-silence-midpoint"]
        item["regions"][0]["alternative_predecessor_edges"] = [{"relationship": "substitution"}]
        item["regions"][2]["uncertainty"] = ["native_timing_overlap_or_nonmonotonic_order"]
        groups, _ = strict_groups(self.pairs)
        self.assertEqual(len(groups), 1)

    def test_coarse_timing_is_preserved_as_lexical_only_uncertainty(self):
        item = self.pairs["parakeet-control--qwen-asr-control"]
        item["regions"][0]["uncertainty"] = ["coarse_or_unavailable_timing_no_word_alignment"]
        groups, _ = strict_groups(self.pairs)
        self.assertEqual(len(groups), 3)
        self.assertTrue(any(link["saved_uncertainty"] for link in groups[0]["frozen_regions"]))

    def test_all_agree_matching_and_differing_are_distinct(self):
        self.assertEqual(self.classify()["category"], "all_agree_reference_match")
        self.assertEqual(self.classify("Heli")["category"], "all_agree_reference_difference")

    def test_two_parakeet_conditions_count_as_one_matching_family(self):
        item = self.classify("Heli", {"parakeet-control": "We saw Heli", "parakeet-silence-midpoint": "We saw Heli"})
        self.assertEqual(item["category"], "exactly_one_family_matches")
        self.assertEqual(item["family_matches"], {"parakeet": True, "qwen": False, "whisper": False})

    def test_multiple_matching_families_and_none_are_explicit(self):
        item = self.classify("Heli", {"parakeet-control": "We saw Heli", "qwen-asr-control": "We saw Heli"})
        self.assertEqual(item["category"], "multiple_families_match")
        item = self.classify("Bob", {"parakeet-control": "We saw Heli"})
        self.assertEqual(item["category"], "no_family_matches")

    def test_reference_boundary_uncertainty_retains_provisional_category(self):
        group = {"token_ranges": {condition: [0, 1] for condition in CONDITIONS}}
        refs = [{"text": "we", "cue_id": "cue", "boundary_uncertainty": True, "annotation_scope_uncertainty": False}]
        traces = {condition: lexical_trace(["we"], ["we"]) for condition in CONDITIONS}
        one = {condition: evidence("We", condition, {}) for condition in CONDITIONS}
        value = classify_group(group, one, traces, {condition: [[0, 1]] for condition in CONDITIONS}, ["we"], refs)
        self.assertEqual(value["category"], "ambiguous_or_insufficient")
        self.assertEqual(value["provisional_lexical_category"], "all_agree_reference_match")

    def test_repetition_and_spelling_queues_are_review_heuristics(self):
        region = {"relation": "substitution", "left": {"text": "Helly go go"}, "right": {"text": "Heli goes"}}
        self.assertEqual(_queues(region), ["capitalized_spelling_review", "repetition_review"])
        records = _repetitions(evidence("go home go home, please", CONDITIONS[0], {}))
        self.assertEqual(records[0]["repeated_phrase_units"], ["go", "home"])
        self.assertEqual(records[0]["hypothesis_unit_range"], [0, 4])

    def test_adjacent_pair_gaps_are_whole_phrase_review(self):
        item = copy.deepcopy(next(iter(self.pairs.values())))
        for region in item["regions"][:2]:
            region["relation"] = "left_only"
            region["right"] = {"token_range": [0, 0], "text": "", "char_span": None}
        tokens = {condition: [[0, 1], [1, 2], [2, 3]] for condition in CONDITIONS}
        traces = {condition: lexical_trace(["we", "saw", "helly"], ["we", "saw", "helly"]) for condition in CONDITIONS}
        result = _phrase_gaps(item, CONDITIONS[:2], tokens, traces)
        self.assertEqual(result[0]["text"], "We saw")
        self.assertEqual(result[0]["canonical_token_count"], 2)


class DisagreementReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.alignment, self.selection = fixture(self.root)

    def test_export_is_posthoc_immutable_and_retains_exact_raw_source_links(self):
        before = {str(path): sha256_file(path) for path in self.root.rglob("*.json")}
        with patch("benchmarks.cross_model_alignment.align_pair", side_effect=AssertionError("No alignment recomputation")):
            output = analyze_disagreements(self.alignment, self.selection, self.root / "outputs")
        report, manifest = read_json(output / "report.json"), read_json(output / "manifest.json")
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["summary"]["category_counts"]["all_agree_reference_match"], 3)
        self.assertEqual(set(report["summary"]["category_counts"]), set(CATEGORIES))
        self.assertEqual(report["region_oracle"]["status"], "unavailable")
        self.assertFalse(report["region_oracle"]["transcript_produced"])
        scene = read_json(output / report["samples"][0]["path"])
        self.assertEqual(scene["pair_reviews"][0]["saved_within_model_evidence"]["raw_pointer"], "/raw/words")
        self.assertEqual(scene["hypotheses"][CONDITIONS[0]]["source_identity"]["manifest_sha256"], "manifest-sha")
        self.assertEqual(scene["groups"][0]["reference_cue_ids"], ["revision-segment-000000"])
        for item in manifest["artifacts"]:
            self.assertEqual(sha256_file(output / item["path"]), item["sha256"])
        for path, digest in before.items():
            self.assertEqual(sha256_file(path), digest)
        self.assertFalse(any("holdout" in item["path"] for item in report["accessed_input_files"]))

    def test_repeat_exports_new_artifacts_with_deterministic_analysis(self):
        first = analyze_disagreements(self.alignment, self.selection, self.root / "outputs")
        second = analyze_disagreements(self.alignment, self.selection, self.root / "outputs")
        self.assertNotEqual(first, second)
        a, b = read_json(first / "report.json"), read_json(second / "report.json")
        self.assertEqual(a["samples"], b["samples"])
        self.assertEqual(a["summary"], b["summary"])

    def test_corrupt_frozen_pair_is_rejected(self):
        record = read_json(self.alignment)["samples"][0]["pairs"][0]
        path = self.alignment.parent / record["path"]
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            analyze_disagreements(self.alignment, self.selection, self.root / "outputs")

    def test_wrong_reference_audio_is_rejected(self):
        selection = read_json(self.selection)
        path = Path(selection["samples"][0]["reference_path"])
        reference = read_json(path)
        reference["input_identity"]["audio_sha256"] = "wrong"
        write_json(path, reference)
        selection["samples"][0]["reference_sha256"] = sha256_file(path)
        write_json(self.selection, selection)
        with self.assertRaisesRegex(ValueError, "same selected audio"):
            analyze_disagreements(self.alignment, self.selection, self.root / "outputs")

    def test_wrong_stream_offset_or_reference_sha_is_rejected(self):
        original = read_json(self.selection)
        for field, value in (("audio_stream", 99), ("start_seconds", 999), ("reference_sha256", "wrong")):
            selection = copy.deepcopy(original)
            selection["samples"][0][field] = value
            write_json(self.selection, selection)
            with self.assertRaises(ValueError):
                analyze_disagreements(self.alignment, self.selection, self.root / "outputs")

    def test_unreviewed_reference_tier_is_rejected_without_promotion(self):
        selection = read_json(self.selection)
        path = Path(selection["samples"][0]["reference_path"])
        reference = read_json(path)
        reference["quality_tier"] = "unverified_embedded"
        write_json(path, reference)
        selection["samples"][0]["reference_sha256"] = sha256_file(path)
        write_json(self.selection, selection)
        with self.assertRaisesRegex(ValueError, "reviewed English"):
            analyze_disagreements(self.alignment, self.selection, self.root / "outputs")


if __name__ == "__main__":
    unittest.main()
