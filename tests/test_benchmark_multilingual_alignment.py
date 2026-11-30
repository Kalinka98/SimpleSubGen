import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.multilingual_alignment import (
    ITERMAX_ALPHA,
    ITERMAX_COUNT,
    LAYER,
    MAX_TOKENS,
    MODEL_REVISION,
    OfflineMultilingualAligner,
    _itermax,
    _mutual,
    align_similarity,
    tokenization_with_offsets,
    words_with_offsets,
)


class _Encoding(dict):
    def __init__(self, ids, offsets, word_ids):
        super().__init__(input_ids=ids, offset_mapping=offsets)
        self._words = word_ids

    def word_ids(self):
        return self._words


class _Tokenizer:
    is_fast = True

    def __init__(self):
        self.options = None
        self.vocabulary = {"[CLS]": 101, "[SEP]": 102}

    def __call__(self, words, **kwargs):
        self.options = kwargs
        ids, offsets, word_ids = [101], [(0, 0)], [None]
        for index, word in enumerate(words):
            for match in re.finditer(r"\w+|[^\w\s]", word):
                token = match.group()
                token_id = self.vocabulary.setdefault(token, len(self.vocabulary) + 200)
                ids.append(token_id)
                offsets.append(match.span())
                word_ids.append(index)
        ids.append(102)
        offsets.append((0, 0))
        word_ids.append(None)
        return _Encoding(ids, offsets, word_ids)

    def convert_ids_to_tokens(self, token_id):
        return next(token for token, index in self.vocabulary.items() if index == token_id)


def _side(text):
    return tokenization_with_offsets(text, _Tokenizer())


def _matrix(source, target, links=()):
    result = [[-0.5] * len(target["subwords"]) for _ in source["subwords"]]
    for source_index, target_index in links:
        result[source_index][target_index] = 0.9
    return result


class MultilingualTokenizationTests(unittest.TestCase):
    def test_original_whitespace_and_punctuation_offsets_are_preserved(self):
        text = "  Hello,\tworld!\nНе.  "
        result = _side(text)
        self.assertEqual(result["text"], text)
        self.assertEqual([word["text"] for word in result["words"]], ["Hello,", "world!", "Не."])
        self.assertEqual([word["char_span"] for word in result["words"]], [[2, 8], [9, 15], [16, 19]])
        self.assertEqual(result["utf8_sha256"], hashlib.sha256(text.encode()).hexdigest())
        for token in result["subwords"]:
            start, end = token["char_span"]
            self.assertEqual(token["original_text"], text[start:end])
        self.assertNotIn("word_timestamps", result)

    def test_contractions_and_repetitions_remain_original_words(self):
        result = _side("I can't, can't go.")
        self.assertEqual([word["text"] for word in result["words"]], ["I", "can't,", "can't", "go."])
        self.assertEqual([token["original_text"] for token in result["subwords"]][1:5], ["can", "'", "t", ","])
        self.assertEqual(result["words"][1]["subword_indices"], [1, 2, 3, 4])

    def test_exact_512_tokens_are_allowed(self):
        result = _side(" ".join(["word"] * 510))
        self.assertEqual(result["token_count_with_special_tokens"], MAX_TOKENS)

    def test_overlong_input_fails_without_truncation(self):
        tokenizer = _Tokenizer()
        with self.assertRaisesRegex(ValueError, "no truncation"):
            tokenization_with_offsets(" ".join(["word"] * 511), tokenizer)
        self.assertFalse(tokenizer.options["truncation"])

    def test_empty_or_whitespace_input_fails(self):
        for text in ("", " \n\t"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "non-whitespace"):
                _side(text)

    def test_fast_offsets_are_required(self):
        tokenizer = _Tokenizer()
        tokenizer.is_fast = False
        with self.assertRaisesRegex(ValueError, "fast tokenizer"):
            tokenization_with_offsets("hello", tokenizer)

    def test_nonstring_inputs_are_rejected(self):
        for invalid in (None, {"reference": "text"}, ["hello"], Path("reference.json")):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                words_with_offsets(invalid)

    def test_fast_offsets_must_be_inside_original_word(self):
        class InvalidTokenizer(_Tokenizer):
            def __call__(self, words, **kwargs):
                result = super().__call__(words, **kwargs)
                result["offset_mapping"][1] = (0, 1000)
                return result

        with self.assertRaisesRegex(ValueError, "character span"):
            tokenization_with_offsets("hello", InvalidTokenizer())

    def test_word_omission_is_not_silently_accepted(self):
        class InvalidTokenizer(_Tokenizer):
            def __call__(self, words, **kwargs):
                result = super().__call__(words, **kwargs)
                result._words[1] = None
                return result

        with self.assertRaisesRegex(ValueError, "omitted"):
            tokenization_with_offsets("hello", InvalidTokenizer())


class MultilingualCorrespondenceTests(unittest.TestCase):
    def test_exact_matrix_agreement_is_deterministic(self):
        source, target = _side("Hello world"), _side("Здравей свят")
        matrix = _matrix(source, target, [(0, 0), (1, 1)])
        first = align_similarity(matrix, source, target)
        second = align_similarity(matrix, source, target)
        self.assertEqual(first, second)
        self.assertEqual(first["methods"]["mutual_argmax"]["subword_links"], [[0, 0], [1, 1]])
        self.assertEqual(first["configuration"]["hidden_layer"], LAYER)
        self.assertEqual(first["configuration"]["subword_pooling"], "none")
        json.dumps(first, ensure_ascii=False, allow_nan=False)

    def test_reordered_phrases_are_explicit_crossings(self):
        source, target = _side("A B C"), _side("В Б А")
        result = align_similarity(_matrix(source, target, [(0, 2), (1, 1), (2, 0)]), source, target)
        method = result["methods"]["mutual_argmax"]
        self.assertEqual(len(method["crossings"]), 3)
        self.assertTrue(all("not_necessarily_an_error" in item["interpretation"] for item in method["crossings"]))

    def test_unmatched_words_are_explicit_not_deleted(self):
        source, target = _side("A missing B"), _side("А Б")
        result = align_similarity([[0.9, -0.1], [0.1, 0.0], [-0.1, 0.9]], source, target)
        self.assertEqual(result["methods"]["mutual_argmax"]["unmatched_source_words"][0]["text"], "missing")
        self.assertEqual(result["tokenization"]["source"]["text"], "A missing B")

    def test_repetitions_are_not_collapsed_or_called_redundant(self):
        source, target = _side("No No No"), _side("Не Не Не")
        result = align_similarity(_matrix(source, target, [(0, 0), (1, 1), (2, 2)]), source, target)
        method = result["methods"]["itermax"]
        self.assertEqual(len(method["word_links"]), 3)
        self.assertEqual(method["ambiguity"]["source_repeated_surfaces"][0]["word_indices"], [0, 1, 2])

    def test_equal_similarity_ties_have_deterministic_first_argmax_and_ambiguity(self):
        source, target = _side("one two"), _side("едно две")
        result = align_similarity([[0.5, 0.5], [0.5, 0.5]], source, target)
        self.assertEqual(result["methods"]["mutual_argmax"]["subword_links"], [[0, 0]])
        self.assertEqual(result["similarity"]["source_row_ranking"][0]["equal_best_target_subword_indices"], [0, 1])
        self.assertEqual(result["similarity"]["source_row_ranking"][0]["best_minus_second_cosine"], 0)

    def test_many_to_many_connected_evidence_preserves_both_sides(self):
        source, target = _side("can't go"), _side("не мога")
        matrix = _matrix(source, target)
        links = {"mutual_argmax": [(0, 0), (1, 1), (3, 1)], "itermax": [(0, 0), (1, 1), (3, 1)]}
        result = align_similarity(matrix, source, target, upstream_links=links)
        component = result["methods"]["itermax"]["components"][0]
        self.assertTrue(component["many_to_many"])
        self.assertEqual(component["source_word_indices"], [0, 1])
        self.assertEqual(component["target_word_indices"], [0, 1])

    def test_one_word_can_have_multiple_subword_links_without_pooling(self):
        source, target = _side("can't"), _side("не мога")
        matrix = _matrix(source, target)
        links = {name: [(0, 0), (1, 1), (2, 1)] for name in ("mutual_argmax", "itermax")}
        result = align_similarity(matrix, source, target, upstream_links=links)
        words = result["methods"]["mutual_argmax"]["word_links"]
        self.assertEqual([(item["source_word_index"], item["target_word_index"]) for item in words], [(0, 0), (0, 1)])
        self.assertEqual(len(words[1]["subword_evidence"]), 2)

    def test_input_text_identity_must_match(self):
        source, target = _side("one"), _side("едно")
        source["text"] = "two"
        with self.assertRaisesRegex(ValueError, "identity differs"):
            align_similarity([[0.9]], source, target)

    def test_exact_original_character_span_must_match(self):
        source, target = _side("one"), _side("едно")
        source["subwords"][0]["char_span"] = [0, 2]
        with self.assertRaisesRegex(ValueError, "character evidence"):
            align_similarity([[0.9]], source, target)

    def test_incomplete_subword_ownership_fails(self):
        source, target = _side("one"), _side("едно")
        source["words"][0]["subword_indices"] = []
        with self.assertRaisesRegex(ValueError, "mapping is incomplete"):
            align_similarity([[0.9]], source, target)

    def test_invalid_similarity_is_rejected(self):
        source, target = _side("one"), _side("едно")
        for invalid in ([[math.nan]], [[math.inf]], [[2.0]], [], [[0.8, 0.2]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                align_similarity(invalid, source, target)

    def test_upstream_links_must_bind_both_methods_and_real_subwords(self):
        source, target = _side("one"), _side("едно")
        for invalid in ({"itermax": [(0, 0)]}, {"itermax": [(9, 9)], "mutual_argmax": [(0, 0)]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                align_similarity([[0.8]], source, target, upstream_links=invalid)

    def test_references_are_not_part_of_alignment_contract_or_file_reads(self):
        source, target = _side("source"), _side("превод")
        with patch("builtins.open", side_effect=AssertionError("no reference reads")), patch.object(
            Path, "read_text", side_effect=AssertionError("no reference reads")
        ):
            result = align_similarity([[0.8]], source, target)
        signature = inspect.signature(OfflineMultilingualAligner.align_pair)
        self.assertEqual(list(signature.parameters), ["self", "source_text", "target_text"])
        self.assertFalse(any("reference" in key for key in result["input_identity"]))

    def test_alignment_does_not_modify_evidence(self):
        source, target = _side("one one"), _side("едно едно")
        matrix = [[0.8, 0.1], [0.1, 0.8]]
        before = copy.deepcopy((source, target, matrix))
        align_similarity(matrix, source, target)
        self.assertEqual((source, target, matrix), before)

    def test_itermax_default_parameters_and_short_sequence_behavior(self):
        self.assertEqual((ITERMAX_COUNT, ITERMAX_ALPHA), (2, 0.9))
        matrix = [[0.9, 0.3, 0.2], [0.8, 0.4, 0.1]]
        self.assertEqual(_itermax(matrix), _mutual(matrix))

    def test_itermax_can_add_links_without_removing_mutual_matches(self):
        matrix = [[0.9, 0.1, 0.1], [0.8, 0.7, 0.1], [0.1, 0.1, 0.9]]
        self.assertTrue(set(_mutual(matrix)) < set(_itermax(matrix)))
        # Default IterMax can attach an unmatched row to a matched column;
        # it does not enforce a bijection or infer the intended translation.
        self.assertIn((1, 0), _itermax(matrix))

    def test_no_heavy_imports_for_diagnostic_or_report_import(self):
        code = (
            "import sys; import benchmarks.multilingual_alignment; "
            "assert not any(name in sys.modules for name in ('torch','transformers','simalign','numpy'))"
        )
        subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)

    def test_only_authorized_revision_and_bounded_cpu_threads(self):
        with tempfile.TemporaryDirectory() as directory:
            for kwargs in ({"model_revision": "other"}, {"threads": 0}, {"threads": 5}, {"threads": True}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    OfflineMultilingualAligner(directory, **kwargs)
            aligner = OfflineMultilingualAligner(directory, model_revision=MODEL_REVISION, threads=2)
            self.assertIsNone(aligner.model)
            self.assertEqual(aligner.load_telemetry, {})


@unittest.skipUnless(os.environ.get("SIMPLESUBGEN_ALIGNMENT_INTEGRATION"), "Explicit isolated CPU integration only")
class InstalledSimAlignParityTests(unittest.TestCase):
    def test_matrix_semantics_match_installed_upstream_defaults(self):
        import numpy as np
        from simalign import SentenceAligner

        randomizer = random.Random(9041)
        matrices = [
            [[0.5] * 4 for _ in range(5)],
            [[0.9, 0.1, 0.1], [0.8, 0.7, 0.1], [0.1, 0.1, 0.9]],
        ]
        for rows in (1, 2, 3, 9, 31):
            for columns in (1, 2, 3, 8, 25):
                for _ in range(3):
                    matrices.append([[randomizer.random() for _ in range(columns)] for _ in range(rows)])
        for matrix in matrices:
            native = np.asarray(matrix, dtype=np.float32)
            forward, backward = SentenceAligner.get_alignment_matrix(native)
            upstream_mutual = sorted(zip(*np.where(forward * backward > 0)))
            upstream_itermax = sorted(zip(*np.where(SentenceAligner.iter_max(native) > 0)))
            exact_values = native.tolist()
            self.assertEqual(_mutual(exact_values), upstream_mutual)
            self.assertEqual(_itermax(exact_values), upstream_itermax)

    @unittest.skipUnless(os.environ.get("SIMPLESUBGEN_ALIGNMENT_MODEL"), "Explicit local model required")
    def test_actual_cpu_adapter_matches_upstream_get_word_aligns_on_identical_model(self):
        from simalign import SentenceAligner

        adapter = OfflineMultilingualAligner(os.environ["SIMPLESUBGEN_ALIGNMENT_MODEL"])
        load = adapter.load()
        self.assertEqual(load["device"], "cpu")
        self.assertEqual(load["observed_parameter_dtypes"], ["torch.float32"])
        source, target = "I cannot go now. No, no.", "Сега не мога да отида. Не, не."
        actual = adapter.align_pair(source, target)
        # Construct the upstream aligner without invoking its remote-capable
        # constructor; it shares the exact local model and slow tokenizer.
        upstream = object.__new__(SentenceAligner)
        upstream.token_type = "bpe"
        upstream.distortion = 0.0
        upstream.matching_methods = ["inter", "itermax"]

        class Loader:
            tokenizer = adapter._slow_tokenizer

            def get_embed_list(self, batch):
                encoded = self.tokenizer(batch, is_split_into_words=True, padding=True, truncation=False, return_tensors="pt")
                with adapter._torch.no_grad():
                    hidden = adapter.model(**encoded.to("cpu"), output_hidden_states=True).hidden_states[LAYER]
                return hidden[:, 1:-1, :]

        upstream.embed_loader = Loader()
        expected = upstream.get_word_aligns(source, target)
        for method, original in (("mutual_argmax", "inter"), ("itermax", "itermax")):
            observed = [(link["source_word_index"], link["target_word_index"]) for link in actual["methods"][method]["word_links"]]
            self.assertEqual(observed, expected[original])
        second = adapter.align_pair(source, target)
        first_without_clock = {key: value for key, value in actual.items() if key != "telemetry"}
        second_without_clock = {key: value for key, value in second.items() if key != "telemetry"}
        self.assertEqual(first_without_clock, second_without_clock)


if __name__ == "__main__":
    unittest.main()
