"""Offline multilingual correspondence evidence, without transcript correction.

The runtime uses SimAlign's unchanged mutual argmax and IterMax on the same
layer-eight multilingual BERT subword embeddings.  Importing this module does
not import Torch, Transformers, NumPy or SimAlign.  The pure matrix helper is
also useful for checking provenance and deterministic correspondence mechanics
without installing an inference environment.

The dependency-free matching helpers adapt the SimAlign 0.4 matching semantics:
https://github.com/cisnlp/simalign/blob/master/simalign/simalign.py

MIT License
Copyright (c) [2020-2021] [Masoud Jalili Sabet, Philipp Dufter]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import math
import os
import re
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

VERSION = "offline-multilingual-simalign-v1"
MODEL_ID = "google-bert/bert-base-multilingual-cased"
MODEL_REVISION = "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
LAYER = 8
MAX_TOKENS = 512
ITERMAX_COUNT = 2
ITERMAX_ALPHA = 0.9
_METHODS = ("mutual_argmax", "itermax")
_WORD = re.compile(r"\S+")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rss() -> dict:
    """Linux process-only observations, not device or process-tree memory."""
    current = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                current = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError):
        pass
    return {
        "process_current_rss_bytes": current,
        "process_lifetime_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        "scope": "current_process_linux_not_process_tree_or_gpu",
        "current_rss_unavailable_reason": None if current is not None else "Linux VmRSS was unavailable",
    }


def words_with_offsets(text: str) -> list[dict]:
    """Use SimAlign's whitespace words, retaining exact original character spans."""
    if not isinstance(text, str):
        raise TypeError("Alignment inputs must be original source and target strings")
    return [
        {"index": index, "text": match.group(), "char_span": [match.start(), match.end()]}
        for index, match in enumerate(_WORD.finditer(text))
    ]


def tokenization_with_offsets(text: str, tokenizer: Any) -> dict:
    """Convert a local fast tokenizer's word-relative offsets into original offsets.

    No normalization or punctuation splitting is performed outside the tokenizer.
    The complete encoding, including special tokens, is checked before inference;
    there is no truncation or automatic subdivision of long groups.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("A fast tokenizer is required for exact character offsets")
    words = words_with_offsets(text)
    if not words:
        raise ValueError("An alignment side must contain at least one non-whitespace word")
    encoded = tokenizer(
        [word["text"] for word in words], is_split_into_words=True,
        add_special_tokens=True, padding=False, truncation=False,
        return_offsets_mapping=True,
    )
    ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    word_ids = encoded.word_ids()
    if not (len(ids) == len(offsets) == len(word_ids)):
        raise ValueError("Tokenizer offsets, word identities and input IDs disagree")
    if len(ids) > MAX_TOKENS:
        raise ValueError(f"Alignment input has {len(ids)} tokens; limit is {MAX_TOKENS}; no truncation")
    subwords = []
    for input_index, (token_id, word_id, offset) in enumerate(zip(ids, word_ids, offsets)):
        if word_id is None:
            continue
        if not isinstance(word_id, int) or not 0 <= word_id < len(words):
            raise ValueError("Tokenizer returned an invalid source word identity")
        start, end = offset
        word = words[word_id]
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(word["text"])):
            raise ValueError("Tokenizer returned an invalid word-relative character span")
        absolute = [word["char_span"][0] + start, word["char_span"][0] + end]
        index = len(subwords)
        subwords.append({
            "index": index, "input_index": input_index,
            "token": tokenizer.convert_ids_to_tokens(token_id), "token_id": int(token_id),
            "word_index": word_id, "char_span": absolute,
            "original_text": text[absolute[0]:absolute[1]],
        })
        word.setdefault("subword_indices", []).append(index)
    if not subwords or any(not word.get("subword_indices") for word in words):
        raise ValueError("Tokenizer omitted an original non-whitespace word")
    return {
        "text": text, "utf8_sha256": _sha(text), "words": words,
        "subwords": subwords, "input_ids": [int(token_id) for token_id in ids],
        "token_count_with_special_tokens": len(ids),
        "word_segmentation": "original_non_whitespace_spans_simalign_split_parity",
        "offset_units": "original_python_unicode_characters_half_open",
        "special_tokens": [
            {"input_index": index, "token_id": int(token_id), "token": tokenizer.convert_ids_to_tokens(token_id)}
            for index, (token_id, word_id) in enumerate(zip(ids, word_ids)) if word_id is None
        ],
        "truncated": False,
    }


def _argmax(values: list[float]) -> int:
    # Python max returns the first maximum, as NumPy's argmax does.
    return max(range(len(values)), key=values.__getitem__)


def _mutual(matrix: list[list[float]]) -> list[tuple[int, int]]:
    forward = [_argmax(row) for row in matrix]
    backward = [_argmax([row[column] for row in matrix]) for column in range(len(matrix[0]))]
    return [(row, column) for row, column in enumerate(forward) if backward[column] == row]


def _itermax(matrix: list[list[float]]) -> list[tuple[int, int]]:
    """Dependency-free semantic equivalent of SimAlign 0.4 iter_max defaults."""
    rows, columns = len(matrix), len(matrix[0])
    links = set(_mutual(matrix))
    if min(rows, columns) <= 2:
        return sorted(links)
    for _ in range(1, ITERMAX_COUNT):
        linked_rows, linked_columns = {r for r, _ in links}, {c for _, c in links}
        mask_x = [float(row not in linked_rows) for row in range(rows)]
        mask_y = [float(column not in linked_columns) for column in range(columns)]
        if not any(mask_x) or not any(mask_y):
            break
        modified = [
            [value * min(1.0, ITERMAX_ALPHA * mask_x[row] + ITERMAX_ALPHA * mask_y[column])
             for column, value in enumerate(values)]
            for row, values in enumerate(matrix)
        ]
        additions = {
            (row, column) for row, column in _mutual(modified)
            if mask_x[row] or mask_y[column]
        }
        if additions <= links:
            break
        links |= additions
    return sorted(links)


def _validate_side(side: dict) -> None:
    text, words, subwords = side.get("text"), side.get("words"), side.get("subwords")
    if not isinstance(text, str) or side.get("utf8_sha256") != _sha(text):
        raise ValueError("Original alignment text identity differs")
    expected = words_with_offsets(text)
    if not isinstance(words, list) or len(words) != len(expected) or not words:
        raise ValueError("Original whitespace words are not completely preserved")
    for word, original in zip(words, expected):
        if any(word.get(field) != original[field] for field in original):
            raise ValueError("Original word text, index or character span differs")
    if not isinstance(subwords, list) or not subwords:
        raise ValueError("An alignment side must contain subword evidence")
    if side.get("token_count_with_special_tokens", MAX_TOKENS + 1) > MAX_TOKENS:
        raise ValueError("Token limit exceeded; no truncation")
    expected_by_word = [[] for _ in words]
    for index, token in enumerate(subwords):
        word_id = token.get("word_index")
        if token.get("index") != index or not isinstance(word_id, int) or not 0 <= word_id < len(words):
            raise ValueError("Subword identity is invalid")
        start, end = token.get("char_span", [None, None])
        lower, upper = words[word_id]["char_span"]
        if not (isinstance(start, int) and isinstance(end, int) and lower <= start < end <= upper):
            raise ValueError("Subword character span is outside its exact original word")
        if token.get("original_text") != text[start:end]:
            raise ValueError("Subword original character evidence differs")
        expected_by_word[word_id].append(index)
    for word, indices in zip(words, expected_by_word):
        if not indices or word.get("subword_indices") != indices:
            raise ValueError("Subword-to-word mapping is incomplete")


def _components(links: list[dict], source: dict, target: dict) -> list[dict]:
    neighbors: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
    for link in links:
        left, right = ("source", link["source_word_index"]), ("target", link["target_word_index"])
        neighbors[left].add(right)
        neighbors[right].add(left)
    visited = set()
    components = []
    for seed in sorted(neighbors):
        if seed in visited:
            continue
        pending, nodes = [seed], set()
        while pending:
            node = pending.pop()
            if node in nodes:
                continue
            nodes.add(node)
            pending.extend(sorted(neighbors[node] - nodes, reverse=True))
        visited |= nodes
        left = sorted(index for language, index in nodes if language == "source")
        right = sorted(index for language, index in nodes if language == "target")
        components.append({
            "source_word_indices": left, "target_word_indices": right,
            "source_char_spans": [source["words"][index]["char_span"] for index in left],
            "target_char_spans": [target["words"][index]["char_span"] for index in right],
            "relationship": f"{len(left)}_to_{len(right)}",
            "many_to_many": len(left) > 1 and len(right) > 1,
            "contiguous_source_words": left == list(range(min(left), max(left) + 1)),
            "contiguous_target_words": right == list(range(min(right), max(right) + 1)),
        })
    return sorted(components, key=lambda value: (value["source_word_indices"], value["target_word_indices"]))


def _repetitions(side: dict) -> list[dict]:
    occurrences: dict[str, list[int]] = defaultdict(list)
    for word in side["words"]:
        occurrences[word["text"].casefold()].append(word["index"])
    return [
        {"casefolded_surface": surface, "word_indices": indices,
         "interpretation": "repeated_surface_correspondence_requires_review"}
        for surface, indices in sorted(occurrences.items()) if len(indices) > 1
    ]


def _method_report(subword_links: list[tuple[int, int]], cosine: list[list[float]],
                   scaled: list[list[float]], source: dict, target: dict) -> dict:
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for left, right in sorted(set(subword_links)):
        if not (0 <= left < len(source["subwords"]) and 0 <= right < len(target["subwords"])):
            raise ValueError("Alignment link is outside native subword evidence")
        source_word = source["subwords"][left]["word_index"]
        target_word = target["subwords"][right]["word_index"]
        grouped[source_word, target_word].append({
            "source_subword_index": left, "target_subword_index": right,
            "cosine": cosine[left][right], "scaled_cosine": scaled[left][right],
        })
    word_links = [
        {"source_word_index": left, "target_word_index": right,
         "source_char_span": source["words"][left]["char_span"],
         "target_char_span": target["words"][right]["char_span"],
         "subword_evidence": evidence}
        for (left, right), evidence in sorted(grouped.items())
    ]
    pairs = sorted(grouped)
    crossings = [
        {"first_word_link": [left, right], "second_word_link": [other_left, other_right],
         "interpretation": "nonmonotonic_correspondence_not_necessarily_an_error"}
        for index, (left, right) in enumerate(pairs)
        for other_left, other_right in pairs[index + 1:]
        if left < other_left and right > other_right
    ]
    linked_source, linked_target = {left for left, _ in pairs}, {right for _, right in pairs}
    return {
        "subword_links": [[left, right] for left, right in sorted(set(subword_links))],
        "word_links": word_links, "components": _components(word_links, source, target),
        "unmatched_source_words": [word for word in source["words"] if word["index"] not in linked_source],
        "unmatched_target_words": [word for word in target["words"] if word["index"] not in linked_target],
        "crossings": crossings,
        "ambiguity": {
            "source_repeated_surfaces": _repetitions(source),
            "target_repeated_surfaces": _repetitions(target),
            "link_scores_are_not_calibrated_confidence": True,
        },
    }


def align_similarity(cosine: list[list[float]], source: dict, target: dict,
                     *, upstream_links: dict[str, list[tuple[int, int]]] | None = None) -> dict:
    """Build correspondence evidence from one common cosine matrix.

    The optional links are supplied only by the installed upstream runtime.  The
    dependency-free default implements the same published matching rules for
    focused tests; it is not an alternative embedding model.
    """
    _validate_side(source)
    _validate_side(target)
    rows, columns = len(source["subwords"]), len(target["subwords"])
    if len(cosine) != rows or any(len(row) != columns for row in cosine):
        raise ValueError("Similarity dimensions must exactly match both original subword sequences")
    values = [[float(value) for value in row] for row in cosine]
    # Floating-point cosine implementations can exceed one by a few ulps. Keep
    # those native values instead of clipping or retuning the matching evidence.
    if any(not math.isfinite(value) or abs(value) > 1.00001 for row in values for value in row):
        raise ValueError("Cosine evidence must contain finite values in the numerical cosine range")
    scaled = [[(value + 1.0) / 2.0 for value in row] for row in values]
    if upstream_links is None:
        links = {"mutual_argmax": _mutual(scaled), "itermax": _itermax(scaled)}
        implementation = "dependency_free_simalign_semantics"
    else:
        if set(upstream_links) != set(_METHODS):
            raise ValueError("Both upstream methods must be provided on the same embeddings")
        links = upstream_links
        implementation = "installed_simalign_get_alignment_matrix_and_iter_max"
    ranking = []
    for index, row in enumerate(values):
        ordered = sorted(range(columns), key=lambda column: (-row[column], column))
        best = row[ordered[0]]
        ranking.append({
            "source_subword_index": index, "best_target_subword_index": ordered[0],
            "equal_best_target_subword_indices": [column for column in range(columns) if row[column] == best],
            "best_minus_second_cosine": None if columns == 1 else best - row[ordered[1]],
        })
    return {
        "schema_version": 1, "kind": "multilingual_alignment_pair", "algorithm_version": VERSION,
        "input_identity": {
            "source_utf8_sha256": source["utf8_sha256"], "target_utf8_sha256": target["utf8_sha256"],
            "source_characters": len(source["text"]), "target_characters": len(target["text"]),
        },
        "configuration": {
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "hidden_layer": LAYER,
            "alignment_level": "subword_then_unique_word_links", "subword_pooling": "none",
            "similarity": "(cosine+1)/2", "distortion": 0.0,
            "itermax_max_count": ITERMAX_COUNT, "itermax_alpha_ratio": ITERMAX_ALPHA,
            "maximum_input_tokens_including_special_tokens": MAX_TOKENS,
            "truncation": False, "word_segmentation": "whitespace_simalign_default",
            "matching_implementation": implementation,
        },
        "tokenization": {"source": source, "target": target},
        "similarity": {"cosine": values, "scaled_cosine": scaled, "source_row_ranking": ranking},
        "methods": {name: _method_report(links[name], values, scaled, source, target) for name in _METHODS},
        "limitations": [
            "Correspondence evidence does not establish translation correctness or source completeness.",
            "No source or target word timestamps are inferred or fabricated.",
            "Subword links can be many-to-many, nonmonotonic, spurious or absent.",
            "Repeated tokens and close similarities are unresolved evidence rather than calibrated confidence.",
            "Text and offsets preserve the supplied strings; no references, review notes or terminology are inputs.",
        ],
    }


class OfflineMultilingualAligner:
    """Pinned local-only CPU BERT embeddings and the installed SimAlign methods."""

    def __init__(self, model_path: Path | str, *, model_revision: str = MODEL_REVISION, threads: int = 4):
        if model_revision != MODEL_REVISION:
            raise ValueError("Only the explicitly authorized model revision is supported")
        if not isinstance(threads, int) or isinstance(threads, bool) or not 1 <= threads <= 4:
            raise ValueError("CPU thread count must be between one and four")
        self.model_path = Path(model_path).resolve(strict=True)
        if not self.model_path.is_dir():
            raise ValueError("An existing local model directory is required")
        self.threads = threads
        self.model = self.tokenizer = self._torch = self._np = self._aligner = None
        self.load_telemetry: dict = {}

    def load(self) -> dict:
        if self.model is not None:
            return dict(self.load_telemetry)
        started = time.perf_counter()
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["OMP_NUM_THREADS"] = str(self.threads)
        os.environ["MKL_NUM_THREADS"] = str(self.threads)
        import numpy as np
        import torch
        from simalign import SentenceAligner
        from transformers import AutoModel, AutoTokenizer, BertTokenizer

        if importlib.metadata.version("simalign") != "0.4":
            raise ValueError("This adapter is pinned to SimAlign 0.4")
        torch.set_num_threads(self.threads)
        interop_note = None
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            interop_note = "Interop pool already initialized; existing thread count recorded."
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), local_files_only=True, trust_remote_code=False, use_fast=True,
        )
        self._slow_tokenizer = BertTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
        if not self.tokenizer.is_fast:
            raise ValueError("The pinned local tokenizer must provide fast character offsets")
        self.model = AutoModel.from_pretrained(
            str(self.model_path), local_files_only=True, trust_remote_code=False,
            output_hidden_states=True, torch_dtype=torch.float32,
        ).to("cpu").eval()
        if self.model.config.model_type != "bert" or self.model.config.max_position_embeddings != MAX_TOKENS:
            raise ValueError("Local assets do not match the authorized multilingual BERT architecture")
        if self.model.config.num_hidden_layers < LAYER:
            raise ValueError("The required hidden layer is unavailable")
        parameters = list(self.model.parameters())
        if any(parameter.device.type != "cpu" or parameter.dtype != torch.float32 for parameter in parameters):
            raise ValueError("The actual loaded model must use CPU FP32 parameters")
        self._torch, self._np, self._aligner = torch, np, SentenceAligner
        self.load_telemetry = {
            "loading_seconds": time.perf_counter() - started,
            "device": "cpu", "observed_parameter_dtypes": sorted({str(p.dtype) for p in parameters}),
            "observed_parameter_devices": sorted({str(p.device) for p in parameters}),
            "parameter_count": sum(parameter.numel() for parameter in parameters),
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "interop_note": interop_note,
            "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "simalign", "numpy", "scikit-learn")},
            "local_files_only": True, "trust_remote_code": False, "evaluation_mode": not self.model.training,
            "model_path": str(self.model_path), "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "revision_evidence": "Caller must bind the authorized snapshot manifest and checkpoint hashes; directory name alone is not proof.",
            "simalign_source_sha256": hashlib.sha256(Path(inspect.getfile(SentenceAligner)).read_bytes()).hexdigest(),
            "adapter_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "fast_tokenizer_class": type(self.tokenizer).__name__,
            "upstream_slow_tokenizer_class": type(self._slow_tokenizer).__name__,
            "memory_after_load": _rss(),
        }
        return dict(self.load_telemetry)

    def align_pair(self, source_text: str, target_text: str) -> dict:
        self.load()
        started = time.perf_counter()
        memory_before = _rss()
        source = tokenization_with_offsets(source_text, self.tokenizer)
        target = tokenization_with_offsets(target_text, self.tokenizer)
        for side in (source, target):
            expected = [token for word in side["words"] for token in self._slow_tokenizer.tokenize(word["text"])]
            observed = [token["token"] for token in side["subwords"]]
            if observed != expected:
                raise ValueError("Fast offsets differ from SimAlign's original slow-tokenizer subword sequence")
        encoded = self.tokenizer(
            [[word["text"] for word in side["words"]] for side in (source, target)],
            is_split_into_words=True, padding=True, truncation=False, return_tensors="pt",
        )
        for index, side in enumerate((source, target)):
            actual_ids = encoded["input_ids"][index, :len(side["input_ids"])].tolist()
            if actual_ids != side["input_ids"]:
                raise ValueError("Batch tokenization differs from exact original offset tokenization")
        with self._torch.inference_mode():
            hidden = self.model(**encoded.to("cpu"), output_hidden_states=True).hidden_states[LAYER]
        vectors = [
            hidden[index, [token["input_index"] for token in side["subwords"]]].cpu().numpy()
            for index, side in enumerate((source, target))
        ]
        # These are the actual upstream methods, not a reimplementation of
        # matching on separately pooled or differently contextualized embeddings.
        scaled = self._aligner.get_similarity(vectors[0], vectors[1])
        forward, backward = self._aligner.get_alignment_matrix(scaled)
        mutual = forward * backward
        iterative = self._aligner.iter_max(scaled)
        upstream = {
            name: sorted((int(row), int(column)) for row, column in zip(*self._np.where(matrix > 0)))
            for name, matrix in (("mutual_argmax", mutual), ("itermax", iterative))
        }
        from sklearn.metrics.pairwise import cosine_similarity

        cosine = cosine_similarity(vectors[0], vectors[1]).tolist()
        result = align_similarity(cosine, source, target, upstream_links=upstream)
        # Keep native float32 values: Python's equivalent arithmetic would
        # otherwise widen the already computed matrix when serializing evidence.
        result["similarity"]["scaled_cosine"] = scaled.tolist()
        result["similarity"]["cosine_provenance"] = "sklearn cosine_similarity on the identical source/target native subword embeddings"
        for method in result["methods"].values():
            for link in method["word_links"]:
                for evidence in link["subword_evidence"]:
                    row, column = evidence["source_subword_index"], evidence["target_subword_index"]
                    evidence["scaled_cosine"] = float(scaled[row, column])
        result["embedding_evidence"] = {
            "source_shape": list(vectors[0].shape), "target_shape": list(vectors[1].shape),
            "source_float32_sha256": hashlib.sha256(vectors[0].tobytes()).hexdigest(),
            "target_float32_sha256": hashlib.sha256(vectors[1].tobytes()).hexdigest(),
            "upstream_word_tokenizer_parity": True, "hidden_layer": LAYER,
        }
        result["telemetry"] = {"pair_seconds": time.perf_counter() - started,
                               "loading_excluded": True, "device": "cpu", "threads": self.threads,
                               "memory_before": memory_before, "memory_after": _rss()}
        return result
