import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.alignment_evaluation import (
    _case_hash,
    _digest,
    _judgment_counts,
    _words,
    evaluate_alignment,
)
from benchmarks.alignment_pilot import METHODS, _manifest
from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json, write_text


class AlignmentEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.packet_path = self.root / "inputs.json"
        self.alignment_path = self.root / "alignment" / "report.json"
        self.judgments_path = self.root / "judgments" / "report.json"
        self.pair = {
            "pair_id": "synthetic--u1",
            "sample_id": "synthetic",
            "unit_id": "u1",
            "source_text": "  A B C D E\n",
            "target_text": "А Б В Г Д",
        }
        self.words = {side: _words(self.pair[side + "_text"]) for side in ("source", "target")}
        write_json(
            self.packet_path,
            {
                "schema_version": 1,
                "kind": "multilingual_alignment_inputs",
                "pairs": [self.pair],
            },
        )
        tokenization = {}
        for side in ("source", "target"):
            tokenization[side] = {
                "text": self.pair[side + "_text"],
                "utf8_sha256": _digest(self.pair[side + "_text"]),
                "words": [
                    {"index": w["word_index"], "char_span": w["char_span"], "text": w["text"]}
                    for w in self.words[side]
                ],
            }
        self.alignment = {
            "schema_version": 1,
            "kind": "multilingual_alignment_pilot",
            "status": "complete",
            "inputs": file_identity(self.packet_path),
            "pairs": [
                {
                    **self.pair,
                    "evidence": {
                        "input_identity": {
                            "source_utf8_sha256": _digest(self.pair["source_text"]),
                            "target_utf8_sha256": _digest(self.pair["target_text"]),
                            "source_characters": len(self.pair["source_text"]),
                            "target_characters": len(self.pair["target_text"]),
                        },
                        "tokenization": tokenization,
                        "methods": {
                            "mutual_argmax": {
                                "word_links": [
                                    self.link(i, j)
                                    for i, j in [(0, 0), (1, 0), (2, 2), (3, 0), (0, 4)]
                                ]
                            },
                            "itermax": {"word_links": [self.link(1, 0)]},
                        },
                    },
                }
            ],
        }
        region = self.region(
            "r1", range(4), range(4), [(0, 0), (1, 1)], [(1, 0)], [2], [2], [3], [3]
        )
        self.labels = {
            "schema_version": 1,
            "kind": "independent_ai_text_alignment_judgments",
            "status": "frozen_before_alignment_execution",
            "annotation_method": "AI-only synthetic text fixture",
            "input_packet": {
                k: v for k, v in file_identity(self.packet_path).items() if k != "mtime_ns"
            },
            "case_hashes": [_case_hash(self.pair)],
            "counts": {},
            "regions": [region],
        }
        self.save_alignment()
        self.save_labels()

    def link(self, i, j):
        result = {"source_word_index": i, "target_word_index": j}
        for side, index in (("source", i), ("target", j)):
            result[side + "_char_span"] = self.words[side][index]["char_span"]
            result[side + "_text"] = self.words[side][index]["text"]
        return result

    def region(self, name, source, target, sure, possible=(), sn=(), tn=(), sx=(), tx=()):
        result = {
            "region_id": name,
            "pair_id": self.pair["pair_id"],
            "sample_id": self.pair["sample_id"],
            "unit_id": self.pair["unit_id"],
            "closed_world": True,
            "sure_links": [self.link(i, j) for i, j in sure],
            "possible_links": [self.link(i, j) for i, j in possible],
        }
        for side, scope, nulls, exclusions in (
            ("source", list(source), list(sn), list(sx)),
            ("target", list(target), list(tn), list(tx)),
        ):
            span = [
                self.words[side][scope[0]]["char_span"][0],
                self.words[side][scope[-1]]["char_span"][1],
            ]
            result[side + "_region_char_span"] = span
            result[side + "_text"] = self.pair[side + "_text"][span[0] : span[1]]
            result[side + "_words"] = [
                dict(
                    self.words[side][i],
                    status="excluded_uncertain"
                    if i in exclusions
                    else "null"
                    if i in nulls
                    else "linked",
                )
                for i in scope
            ]
            result["scored_" + side + "_word_indices"] = sorted(set(scope) - set(exclusions))
            result[side + "_null_word_indices"] = nulls
            result["excluded_" + side + "_word_indices"] = exclusions
            result["uncertain_" + side + "_word_indices"] = exclusions
            result["punctuation_" + side + "_word_indices"] = []
        result["eligible_pair_count"] = len(result["scored_source_word_indices"]) * len(
            result["scored_target_word_indices"]
        )
        return result

    def save_alignment(self):
        write_json(self.alignment_path, self.alignment)
        write_text(self.alignment_path.with_suffix(".md"), "Synthetic alignment fixture\n")
        _manifest(self.alignment_path.parent, {"inputs": self.alignment["inputs"]})

    def save_labels(self):
        self.labels["counts"] = _judgment_counts(self.labels["regions"])
        write_json(self.judgments_path, self.labels)
        write_text(self.judgments_path.with_suffix(".md"), "Synthetic judgments fixture\n")
        write_json(
            self.judgments_path.parent / "manifest.json",
            {
                "schema_version": 1,
                "kind": "frozen_alignment_judgment_manifest",
                "status": self.labels["status"],
                "input_packet": self.labels["input_packet"],
                "case_hashes": self.labels["case_hashes"],
                "counts": self.labels["counts"],
                "files": [
                    {"path": p.name, "sha256": sha256_file(p), "size_bytes": p.stat().st_size}
                    for p in (self.judgments_path, self.judgments_path.with_suffix(".md"))
                ],
            },
        )

    def evaluate(self):
        output = evaluate_alignment(self.alignment_path, self.judgments_path, self.root / "outputs")
        return output, read_json(output / "report.json")

    def test_formulas_null_diagnostics_and_separate_packet_coverage(self):
        output, report = self.evaluate()
        method = report["methods"]["mutual_argmax"]
        metrics = method["corpus"]
        self.assertEqual(metrics["predicted_links"], 3)
        self.assertEqual(metrics["predicted_acceptable_links"], 2)
        self.assertEqual(metrics["recovered_sure_links"], 1)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["alignment_error_rate"], 0.4)
        self.assertEqual(method["unscored_prediction_count"], 2)
        self.assertEqual(method["adjudicated_scope_coverage"]["source_word_coverage"], 1)
        self.assertEqual(method["full_packet_algorithm_coverage"]["source_word_coverage"], 0.8)
        self.assertEqual(report["scope"]["source_scope_fraction_of_packet"], 0.6)
        evidence = method["false_correspondence_evidence"]
        self.assertEqual(len(evidence), 1)
        self.assertEqual((evidence[0]["source_text"], evidence[0]["target_text"]), ("C", "В"))
        self.assertTrue(evidence[0]["source_explicit_null"])
        self.assertTrue(evidence[0]["target_explicit_null"])
        manifest = read_json(output / "manifest.json")
        self.assertEqual(manifest["files"]["report.json"], sha256_file(output / "report.json"))
        self.assertEqual((output / "report.json").stat().st_mode & 0o222, 0)
        self.assertEqual(self.labels, read_json(self.judgments_path))

    def test_possible_links_count_for_precision_but_not_sure_recall(self):
        _, report = self.evaluate()
        metrics = report["methods"]["itermax"]["corpus"]
        self.assertEqual(metrics["precision"], 1)
        self.assertEqual(metrics["recall"], 0)
        self.assertAlmostEqual(metrics["alignment_error_rate"], 2 / 3)

    def test_repeated_regions_and_duplicate_predictions_are_not_double_counted(self):
        repeat = copy.deepcopy(self.labels["regions"][0])
        repeat["region_id"] = "repeat"
        self.labels["regions"].append(repeat)
        self.alignment["pairs"][0]["evidence"]["methods"]["mutual_argmax"]["word_links"].append(
            self.link(0, 0)
        )
        self.save_labels()
        self.save_alignment()
        _, report = self.evaluate()
        metrics = report["methods"]["mutual_argmax"]["corpus"]
        self.assertEqual(
            (metrics["sure_links"], metrics["acceptable_links"], metrics["predicted_links"]),
            (2, 3, 3),
        )
        self.assertEqual(report["scope"]["unique_eligible_word_pairs"], 9)
        self.assertEqual(report["scope"]["source_scored_words"], 3)
        self.assertEqual(len(report["regions"]), 4)

    def test_cross_region_link_does_not_enter_union_cartesian_product(self):
        self.labels["regions"].append(self.region("r2", [4], [4], [(4, 4)]))
        self.save_labels()
        _, report = self.evaluate()
        self.assertEqual(report["scope"]["unique_eligible_word_pairs"], 10)
        method = report["methods"]["mutual_argmax"]
        self.assertEqual(method["corpus"]["predicted_links"], 3)
        self.assertEqual(method["unscored_prediction_count"], 2)

    def test_zero_denominators_are_null(self):
        self.labels["regions"] = [self.region("nulls", [0], [0], [], sn=[0], tn=[0])]
        for method in METHODS:
            self.alignment["pairs"][0]["evidence"]["methods"][method]["word_links"] = []
        self.save_labels()
        self.save_alignment()
        _, report = self.evaluate()
        metrics = report["methods"]["mutual_argmax"]["corpus"]
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["alignment_error_rate"])

    def test_report_and_label_manifest_hash_tampering_is_rejected(self):
        for path in (self.alignment_path, self.judgments_path):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    self.evaluate()
                path.write_bytes(original)

    def test_packet_content_tampering_is_rejected(self):
        packet = read_json(self.packet_path)
        packet["pairs"][0]["target_text"] += "!"
        write_json(self.packet_path, packet)
        with self.assertRaisesRegex(ValueError, "packet identity changed"):
            self.evaluate()

    def test_rebound_label_packet_and_case_hash_tampering_is_rejected(self):
        original = copy.deepcopy(self.labels)
        self.labels["input_packet"]["sha256"] = "changed"
        self.save_labels()
        with self.assertRaisesRegex(ValueError, "packet identity mismatch"):
            self.evaluate()
        self.labels = original
        self.labels["case_hashes"][0]["source_sha256"] = "changed"
        self.save_labels()
        with self.assertRaisesRegex(ValueError, "case/source/target hash mismatch"):
            self.evaluate()

    def test_rebound_labeled_word_and_link_span_tampering_is_rejected(self):
        original = copy.deepcopy(self.labels)
        self.labels["regions"][0]["source_words"][0]["word_index"] = 1
        self.save_labels()
        with self.assertRaisesRegex(ValueError, "word index/text/span mismatch"):
            self.evaluate()
        self.labels = original
        self.labels["regions"][0]["sure_links"][0]["target_char_span"] = [0, 2]
        self.save_labels()
        with self.assertRaisesRegex(ValueError, "Link character span mismatch"):
            self.evaluate()

    def test_partial_word_region_bounds_are_rejected(self):
        region = self.labels["regions"][0]
        region["source_region_char_span"][0] += 1
        a, b = region["source_region_char_span"]
        region["source_text"] = self.pair["source_text"][a:b]
        self.save_labels()
        with self.assertRaisesRegex(ValueError, "complete word bounds"):
            self.evaluate()

    def test_rebound_prediction_and_tokenization_tampering_is_rejected(self):
        original = copy.deepcopy(self.alignment)
        self.alignment["pairs"][0]["evidence"]["methods"]["itermax"]["word_links"][0][
            "source_char_span"
        ] = [0, 1]
        self.save_alignment()
        with self.assertRaisesRegex(ValueError, "Link character span mismatch"):
            self.evaluate()
        self.alignment = original
        self.alignment["pairs"][0]["evidence"]["tokenization"]["source"]["words"][0]["text"] = (
            "wrong"
        )
        self.save_alignment()
        with self.assertRaisesRegex(ValueError, "word tokenization mismatch"):
            self.evaluate()

    def test_unlisted_artifact_and_manifest_metadata_tampering_is_rejected(self):
        extra = self.judgments_path.parent / "unlisted.txt"
        extra.write_text("extra")
        with self.assertRaisesRegex(ValueError, "file set mismatch"):
            self.evaluate()
        extra.unlink()
        manifest_path = self.judgments_path.parent / "manifest.json"
        manifest = read_json(manifest_path)
        manifest["counts"] = {"changed": 1}
        write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "manifest counts mismatch"):
            self.evaluate()

    def test_only_exact_report_bound_optional_runtime_snapshots_are_accepted(self):
        source = self.alignment_path.parent / "runtime-sources" / "alignment_pilot.py"
        write_text(source, "# Synthetic runtime provenance, never executed\n")
        self.alignment["implementation_sha256"] = {"alignment_pilot.py": sha256_file(source)}
        self.save_alignment()
        # Runtime copies may postdate the original manifest, but the report binds their hashes.
        manifest_path = self.alignment_path.parent / "manifest.json"
        manifest = read_json(manifest_path)
        del manifest["files"]["runtime-sources/alignment_pilot.py"]
        write_json(manifest_path, manifest)
        self.evaluate()
        source.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Artifact manifest hash mismatch"):
            self.evaluate()

    def test_cli_registration_is_lazy_and_has_no_model_imports(self):
        script = (
            "import sys; from benchmarks.__main__ import parser; "
            "args=parser().parse_args(['alignment-evaluate','--alignment-report','a',"
            "'--judgments','b','--output-root','c']); "
            "assert args.command == 'alignment-evaluate'; "
            "assert 'benchmarks.alignment_evaluation' not in sys.modules; "
            "import benchmarks.alignment_evaluation; "
            "assert not any(m in sys.modules for m in ('torch','transformers','numpy'))"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
