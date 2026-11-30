import copy
import hashlib
import json
import stat
import tempfile
import unittest
from pathlib import Path

from benchmarks.artifacts import file_identity, read_json, write_json
from benchmarks.phrase_evaluation import evaluate_phrase_policies, score_phrase_predictions


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def fixture():
    pair = {"pair_id": "scene--u1", "sample_id": "scene", "unit_id": "u1"}
    for side, words, prefix in (("source", "ABCDEF", "s"), ("target", "АБВГДЕ", "t")):
        phrases, text = [], ""
        for i, word in enumerate(words):
            start = len(text)
            text += word + ". "
            phrases.append({
                "phrase_id": f"u1:{prefix}{i}", "text": word + ". ",
                "char_span": [start, len(text)], "content_char_span": [start, len(text) - 1],
                "boundary_reason": "sentence_punctuation",
            })
        pair[f"{side}_text"], pair[f"{side}_phrases"] = text, phrases
    packet = {"schema_version": 1, "kind": "independent_phrase_judgment_inputs", "pairs": [pair]}
    packet_hash = digest(canonical(packet))
    case = {"pair_id": pair["pair_id"]}
    for side in ("source", "target"):
        case[f"{side}_text_sha256"] = digest(pair[f"{side}_text"].encode())
        case[f"{side}_phrases_canonical_sha256"] = digest(canonical(pair[f"{side}_phrases"]))
    case["phrase_bytes_sha256"] = digest(canonical({
        "source_phrases": pair["source_phrases"], "target_phrases": pair["target_phrases"],
    }))
    regions = []
    for name, selected, sure, possible, nulls, excluded in (
        ("r1", [0, 1], [[0, 0], [1, 1]], [[0, 1]], [], []),
        ("r2", [2, 3, 4], [[2, 2]], [], [3], [4]),
    ):
        region = {"region_id": name, "pair_id": pair["pair_id"], "closed_world_scope": True,
                  "sure_links": sure, "possible_links": possible}
        for side in ("source", "target"):
            region[f"{side}_phrase_indices"] = selected[:]
            region[f"{side}_phrases"] = [dict(phrase_index=i, **pair[f"{side}_phrases"][i])
                                          for i in selected]
            region[f"{side}_only_phrase_indices"] = nulls[:]
            region[f"excluded_{side}_phrase_indices"] = excluded[:]
        regions.append(region)
    judgments = {
        "schema_version": 1, "kind": "independent_ai_phrase_judgments", "status": "frozen",
        "input_packet": {"sha256": packet_hash}, "case_hashes": [case], "regions": regions,
        "annotation_provenance": {"human_reviewed": False, "audio_reviewed": False},
        "limitations": ["AI text-only"],
    }
    predictions = {
        "schema_version": 1, "kind": "phrase_policy_predictions",
        "input_packet": {"sha256": packet_hash},
        "artifact_identities": [{"sha256": "b" * 64, "path": "saved-policy.json"}],
        "conditions": {"broad": {pair["pair_id"]: [
            group([0, 1], [0, 1]), group([2], [2]),
            group([3], [], "source_only"), group([], [3], "target_only"),
        ]}},
    }
    return packet, judgments, predictions, packet_hash


def group(source, target, kind="supported", ambiguous=False):
    return {"source_phrase_indices": source, "target_phrase_indices": target,
            "kind": kind, "ambiguous": ambiguous}


class PhraseEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.packet, self.judgments, self.predictions, self.packet_hash = fixture()

    def score(self):
        return score_phrase_predictions(
            self.packet, self.judgments, self.predictions, packet_sha256=self.packet_hash,
        )

    def test_many_to_many_cartesian_precision_possible_recall_and_nulls(self):
        score = self.score()["conditions"]["broad"]
        corpus = score["corpus"]
        self.assertEqual(corpus["predicted_edge_count"], 5)
        self.assertEqual(corpus["matched_allowable_edge_count"], 4)
        self.assertEqual(corpus["matched_sure_edge_count"], 3)
        self.assertEqual(corpus["false_edge_count"], 1)
        self.assertAlmostEqual(corpus["precision"], 4 / 5)
        self.assertEqual(corpus["recall"], 1)
        self.assertAlmostEqual(corpus["f1"], 8 / 9)
        self.assertAlmostEqual(corpus["phrase_alignment_error_rate"], 1 / 8)
        self.assertEqual(score["regions"][0]["false_edges"], [[1, 0]])
        for side in ("source", "target"):
            self.assertEqual(corpus[f"{side}_phrase_coverage"], 1)
            self.assertEqual(corpus[f"{side}_null"]["decision_accuracy"], 1)
            self.assertEqual(corpus[f"{side}_null"]["null_precision"], 1)
            self.assertEqual(corpus[f"{side}_null"]["null_recall"], 1)
        self.assertEqual(score["prediction_summary"]["many_to_many_cartesian_group_count"], 1)

    def test_deduplicate_edges_without_changing_quality(self):
        baseline = self.score()["conditions"]["broad"]["corpus"]
        self.predictions["conditions"]["broad"]["scene--u1"].append(group([0, 1], [0, 1]))
        condition = self.score()["conditions"]["broad"]
        self.assertEqual(condition["corpus"], baseline)
        self.assertEqual(condition["prediction_summary"]["duplicate_expanded_edge_count"], 4)

    def test_scope_exclusion_cross_region_and_unselected_are_not_false_edges(self):
        self.predictions["conditions"]["broad"]["scene--u1"] = [
            group([0], [2]), group([4], [2]), group([5], [5]),
            group([4, 5], [], "source_only"), group([], [4, 5], "target_only"),
        ]
        condition = self.score()["conditions"]["broad"]
        self.assertEqual(condition["corpus"]["predicted_edge_count"], 0)
        self.assertEqual(condition["corpus"]["false_edge_count"], 0)
        self.assertEqual(condition["unscored_predictions"], {
            "excluded_edge_count": 1, "cross_region_edge_count": 1,
            "outside_selected_scope_edge_count": 1, "source_only_phrase_count": 2,
            "target_only_phrase_count": 2, "total_edge_count": 3,
        })
        self.assertIsNone(condition["corpus"]["precision"])
        self.assertEqual(condition["corpus"]["recall"], 0)
        self.assertEqual(condition["corpus"]["source_phrase_coverage"], 0)

    def test_missing_predictions_do_not_earn_correct_nonnull_decisions(self):
        self.predictions["conditions"]["broad"] = {}
        corpus = self.score()["conditions"]["broad"]["corpus"]
        for side in ("source", "target"):
            nulls = corpus[f"{side}_null"]
            self.assertEqual(nulls["decision_accuracy"], 0)
            self.assertEqual(nulls["missing_decision_count"], 4)
            self.assertEqual(nulls["null_false_negative_count"], 1)
            self.assertIsNone(nulls["null_precision"])
            self.assertEqual(nulls["null_recall"], 0)

    def test_contradictory_null_and_supported_prediction_is_not_correct_decision(self):
        self.predictions["conditions"]["broad"]["scene--u1"].append(group([3], [3]))
        corpus = self.score()["conditions"]["broad"]["corpus"]
        for side in ("source", "target"):
            nulls = corpus[f"{side}_null"]
            self.assertEqual(nulls["conflicting_decision_count"], 1)
            self.assertEqual(nulls["decision_accuracy"], 3 / 4)
            self.assertEqual(nulls["null_precision"], 1)
        self.assertEqual(corpus["false_edge_count"], 2)

    def test_ambiguous_primary_groups_remain_and_strict_variant_is_separate(self):
        self.predictions["conditions"]["broad"]["scene--u1"][0]["ambiguous"] = True
        condition = self.score()["conditions"]["broad"]
        self.assertEqual(condition["corpus"]["predicted_edge_count"], 5)
        self.assertEqual(condition["regions"][0]["edges_from_ambiguous_group_count"], 4)
        self.assertTrue(condition["prediction_groups"]["scene--u1"][0]["ambiguous"])
        strict = condition["strict_unambiguous"]
        self.assertEqual(strict["corpus"]["predicted_edge_count"], 1)
        self.assertEqual(strict["corpus"]["precision"], 1)
        self.assertEqual(strict["corpus"]["recall"], 1 / 3)

    def test_paired_comparisons_and_inputs_are_unchanged(self):
        self.predictions["conditions"]["precise"] = {"scene--u1": [
            group([0], [0]), group([1], [1]), group([2], [2]),
            group([3], [], "source_only"), group([], [3], "target_only"),
        ]}
        before = copy.deepcopy((self.packet, self.judgments, self.predictions))
        report = self.score()
        self.assertEqual((self.packet, self.judgments, self.predictions), before)
        paired = report["paired_region_comparisons"][0]
        self.assertEqual(paired["condition_a"], "broad")
        self.assertEqual(paired["condition_b"], "precise")
        self.assertEqual(paired["regions"][0]["false_edge_count_delta"], -1)
        self.assertEqual(paired["regions"][1]["false_edge_count_delta"], 0)
        self.assertGreater(paired["corpus_deltas"]["precision_delta"], 0)
        self.assertEqual(report["prediction_provenance"]["artifact_identities"],
                         self.predictions["artifact_identities"])
        self.assertFalse(report["judgment_annotation_provenance"]["human_reviewed"])

    def test_whole_packet_and_every_case_hash_are_required(self):
        with self.assertRaisesRegex(ValueError, "packet_sha256"):
            score_phrase_predictions(self.packet, self.judgments, self.predictions)
        for side in ("judgments", "predictions"):
            with self.subTest(side=side):
                item = getattr(self, side)
                original = item["input_packet"]["sha256"]
                item["input_packet"]["sha256"] = "a" * 64
                with self.assertRaisesRegex(ValueError, "packet SHA-256 mismatch"):
                    self.score()
                item["input_packet"]["sha256"] = original
        for key in ("source_text_sha256", "target_text_sha256", "phrase_bytes_sha256",
                    "source_phrases_canonical_sha256", "target_phrases_canonical_sha256"):
            with self.subTest(key=key):
                original = self.judgments["case_hashes"][0][key]
                self.judgments["case_hashes"][0][key] = "0" * 64
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    self.score()
                self.judgments["case_hashes"][0][key] = original
        self.judgments["case_hashes"] = []
        with self.assertRaisesRegex(ValueError, "every packet pair"):
            self.score()

    def test_original_phrase_ids_and_spans_must_match(self):
        for key, bad in (("phrase_id", "wrong"), ("char_span", [1, 3]),
                         ("content_char_span", [0, 1]), ("text", "wrong")):
            with self.subTest(key=key):
                original = copy.deepcopy(self.judgments["regions"][0]["source_phrases"][0])
                self.judgments["regions"][0]["source_phrases"][0][key] = bad
                with self.assertRaisesRegex(ValueError, "IDs, spans or text"):
                    self.score()
                self.judgments["regions"][0]["source_phrases"][0] = original
        self.packet["pairs"][0]["source_phrases"][0]["char_span"] = [1, 3]
        with self.assertRaisesRegex(ValueError, "partition"):
            self.score()

    def test_invalid_indices_groups_and_judgment_links_are_rejected(self):
        for invalid in (group([True], [0]), group([0, 0], [0]), group([6], [0]),
                        group([], [0]), group([0], [0], "source_only"),
                        group([0], [0], ambiguous="yes")):
            with self.subTest(invalid=invalid):
                self.predictions["conditions"]["broad"]["scene--u1"] = [invalid]
                with self.assertRaises(ValueError):
                    self.score()
        self.packet, self.judgments, self.predictions, self.packet_hash = fixture()
        self.judgments["regions"][0]["sure_links"].append([0, 2])
        with self.assertRaisesRegex(ValueError, "outside selected"):
            self.score()

    def test_predictions_can_supply_bound_original_phrase_records(self):
        group0 = self.predictions["conditions"]["broad"]["scene--u1"][0]
        group0["source_phrases"] = copy.deepcopy(self.judgments["regions"][0]["source_phrases"])
        self.score()
        group0["source_phrases"][0]["phrase_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Predicted original phrase"):
            self.score()

    def test_wrapper_freezes_unique_outputs_and_preserves_input_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            packet_path, judgments_path, predictions_path = [root / name for name in (
                "packet.json", "judgments.json", "predictions.json",
            )]
            write_json(packet_path, self.packet)
            actual_digest = digest(packet_path.read_bytes())
            self.judgments["input_packet"]["sha256"] = actual_digest
            self.predictions["input_packet"]["sha256"] = actual_digest
            saved_policy = root / "saved-policy.json"
            saved_policy.write_bytes(b"unchanged saved policy output")
            self.predictions["artifact_identities"] = [file_identity(saved_policy)]
            write_json(judgments_path, self.judgments)
            write_json(predictions_path, self.predictions)
            originals = {p: p.read_bytes() for p in (packet_path, judgments_path, predictions_path)}
            folders = []
            try:
                first = evaluate_phrase_policies(
                    packet_path, judgments_path, predictions_path, root / "outputs",
                )
                folders.append(first)
                first_files = {p.name: p.read_bytes() for p in first.iterdir()}
                second = evaluate_phrase_policies(
                    packet_path, judgments_path, predictions_path, root / "outputs",
                )
                folders.append(second)
                self.assertNotEqual(first, second)
                self.assertEqual({p.name: p.read_bytes() for p in first.iterdir()}, first_files)
                self.assertEqual({p: p.read_bytes() for p in originals}, originals)
                report = read_json(first / "report.json")
                self.assertEqual(report["status"], "frozen")
                self.assertEqual(report["input_artifacts"]["packet"]["sha256"], actual_digest)
                self.assertEqual(report["verified_prediction_artifacts"],
                                 [file_identity(saved_policy)])
                manifest = read_json(first / "manifest.json")
                for name, expected in manifest["files"].items():
                    self.assertEqual(digest((first / name).read_bytes()), expected)
                for folder in folders:
                    self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o555)
                    self.assertTrue(all(stat.S_IMODE(p.stat().st_mode) == 0o444
                                        for p in folder.iterdir()))
            finally:
                for folder in folders:
                    folder.chmod(0o755)
                    for path in folder.iterdir():
                        path.chmod(0o644)

    def test_wrapper_rejects_changed_prediction_artifacts_and_judgment_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            packet_path, judgments_path, predictions_path = [root / name for name in (
                "packet.json", "judgments.json", "predictions.json",
            )]
            write_json(packet_path, self.packet)
            actual_digest = digest(packet_path.read_bytes())
            self.judgments["input_packet"]["sha256"] = actual_digest
            self.predictions["input_packet"]["sha256"] = actual_digest
            saved_policy = root / "saved-policy.json"
            saved_policy.write_bytes(b"saved policy output")
            self.predictions["artifact_identities"] = [file_identity(saved_policy)]
            write_json(judgments_path, self.judgments)
            write_json(predictions_path, self.predictions)
            saved_policy.write_bytes(b"modified policy output")
            with self.assertRaisesRegex(ValueError, "artifact path or SHA-256 mismatch"):
                evaluate_phrase_policies(
                    packet_path, judgments_path, predictions_path, root / "outputs",
                )
            self.predictions["artifact_identities"] = [file_identity(saved_policy)]
            write_json(predictions_path, self.predictions)
            write_json(root / "manifest.json", {
                "schema_version": 1, "kind": "frozen_independent_ai_phrase_judgment_manifest",
                "status": "frozen", "files": {judgments_path.name: "0" * 64},
            })
            with self.assertRaisesRegex(ValueError, "judgment manifest hash mismatch"):
                evaluate_phrase_policies(
                    packet_path, judgments_path, predictions_path, root / "outputs",
                )
            self.assertFalse((root / "outputs").exists())


if __name__ == "__main__":
    unittest.main()
