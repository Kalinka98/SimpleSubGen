import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import source_terminology as terminology
from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json


def _plan(tmp_path, text="Orion and orion use NX and 42 microcrystals. Microcrystals recur."):
    root = tmp_path / "preparation"
    scenes, files = [], {}
    for sample_id in terminology.SCENES:
        path = root / "inference-inputs" / sample_id / "transcript.json"
        document = {
            "schema_version": 1, "kind": "transcript", "language": "en",
            "sample_id": sample_id, "source_identity": {"sha256": "a" * 64},
            "canonical_text": text, "text": text,
            "segments": [{"start": 0.0, "end": 1.0, "text": text}],
        }
        write_json(path, document)
        scenes.append({
            "sample_id": sample_id, "split": "development", "transcript": file_identity(path),
            "english_source": {"path": str(root / "references" / "never-open-en.json"),
                               "sha256": "a" * 64},
            "other_reference": str(root / "references" / "never-open-other.json"),
        })
        files[path.relative_to(root).as_posix()] = sha256_file(path)
    path = root / "report.json"
    write_json(path, {
        "schema_version": 1, "kind": "translation_benchmark_preparation",
        "preparation_version": "translation-quality-refinement-v1",
        "status": "prepared_no_inference", "scenes": scenes,
        "unread_operator_notes": "SENTINEL_DO_NOT_EXPORT",
    })
    files[path.name] = sha256_file(path)
    write_json(root / "manifest.json", {
        "schema_version": 1, "kind": "translation_preparation_manifest", "files": files,
    })
    return path


def _refresh(plan_path):
    plan = read_json(plan_path)
    manifest = read_json(plan_path.parent / "manifest.json")
    for scene in plan["scenes"]:
        path = Path(scene["transcript"]["path"])
        scene["transcript"] = file_identity(path)
        manifest["files"][path.relative_to(plan_path.parent).as_posix()] = sha256_file(path)
    write_json(plan_path, plan)
    manifest["files"][plan_path.name] = sha256_file(plan_path)
    write_json(plan_path.parent / "manifest.json", manifest)


class SourceTerminologyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_exact_source_occurrences_records_context_and_broad_categories(self):
        tmp_path = self.tmp_path
        plan = _plan(tmp_path, "Orion and orion use NX and 42 microcrystals.\nMicrocrystals recur.")
        result = terminology.prepare_source_terminology(plan, tmp_path / "output")
        ledger = read_json(result / "ledgers" / f"{terminology.SCENES[0]}.json")
        candidates = {item["normalized_english"]: item for item in ledger["candidates"]}
        assert len(candidates["orion"]["occurrences"]) == 2
        assert "proper_name_candidate" in candidates["orion"]["categories"]
        assert candidates["nx"]["categories"] == ["acronym_candidate"]
        assert candidates["42"]["categories"] == ["number_candidate"]
        assert "recurring_lexical_candidate" in candidates["microcrystals"]["categories"]
        records = {r["record_id"]: r for r in ledger["source_records"]}
        for candidate in candidates.values():
            assert "Unverified" in candidate["uncertainty"]
            for occurrence in candidate["occurrences"]:
                start, end = occurrence["char_span"]
                assert ledger["canonical_text"][start:end] == occurrence["surface"]
                context = occurrence["english_context"]
                assert ledger["canonical_text"][slice(*context["char_span"])] == context["text"]
                for evidence in occurrence["source_records"]:
                    record = records[evidence["record_id"]]
                    assert record["text"][slice(*evidence["record_char_span"])] == occurrence["surface"]


    def test_only_declared_english_inputs_are_opened_and_no_metadata_is_exported(self):
        tmp_path = self.tmp_path
        plan = _plan(tmp_path)
        allowed = {plan, plan.parent / "manifest.json", Path(terminology.__file__).resolve()}
        allowed.update(plan.parent / "inference-inputs" / s / "transcript.json"
                       for s in terminology.SCENES)
        opened = []
        original = Path.open

        def guarded_open(path, mode="r", *args, **kwargs):
            if "r" in mode:
                assert path.resolve() in allowed, f"Unexpected read: {path}"
                opened.append(path.resolve())
            return original(path, mode, *args, **kwargs)

        # Output hashing is expected; it cannot introduce other input documents.
        output = tmp_path / "output"

        def bounded_open(path, mode="r", *args, **kwargs):
            if path.resolve().is_relative_to(output):
                return original(path, mode, *args, **kwargs)
            return guarded_open(path, mode, *args, **kwargs)

        with mock.patch.object(Path, "open", bounded_open):
            result = terminology.prepare_source_terminology(plan, output)
        assert set(opened) == allowed
        payload = "".join(p.read_text() for p in result.rglob("*.json"))
        assert "SENTINEL_DO_NOT_EXPORT" not in payload
        assert "never-open" not in payload
        for key in ("target_language", "preferred_translation", "prompt", "other_reference"):
            assert f'"{key}"' not in payload


    def test_deterministic_bytes_and_immutable_repeat(self):
        tmp_path = self.tmp_path
        plan = _plan(tmp_path)
        first = terminology.prepare_source_terminology(plan, tmp_path / "one")
        second = terminology.prepare_source_terminology(plan, tmp_path / "two")
        first_files = {p.relative_to(first): p.read_bytes() for p in first.rglob("*.json")}
        assert first.name == second.name
        assert first_files == {p.relative_to(second): p.read_bytes() for p in second.rglob("*.json")}
        manifest = read_json(first / "manifest.json")
        assert all(sha256_file(first / p) == digest for p, digest in manifest["files"].items())
        with self.assertRaises(FileExistsError):
            terminology.prepare_source_terminology(plan, tmp_path / "one")
        assert first_files == {p.relative_to(first): p.read_bytes() for p in first.rglob("*.json")}


    def test_changed_plan_or_frozen_document_is_rejected(self):
        tmp_path = self.tmp_path
        plan = _plan(tmp_path)
        with plan.open("a") as handle:
            handle.write(" ")
        with self.assertRaisesRegex(ValueError, "immutable completed"):
            terminology.prepare_source_terminology(plan, tmp_path / "output")
        _refresh(plan)
        source = plan.parent / "inference-inputs" / terminology.SCENES[0] / "transcript.json"
        with source.open("a") as handle:
            handle.write(" ")
        with self.assertRaisesRegex(ValueError, "identity differs"):
            terminology.prepare_source_terminology(plan, tmp_path / "output")


    def _assert_scope_rejected(self, change):
        tmp_path = self.tmp_path
        plan_path = _plan(tmp_path)
        plan = read_json(plan_path)
        if change == "holdout":
            plan["scenes"][0]["split"] = "holdout"
        elif change == "extra_scene":
            plan["scenes"].append({"sample_id": "unseen", "split": "development"})
        else:
            plan["scenes"][0]["transcript"]["path"] = str(plan_path)
        write_json(plan_path, plan)
        manifest = read_json(plan_path.parent / "manifest.json")
        manifest["files"][plan_path.name] = sha256_file(plan_path)
        write_json(plan_path.parent / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "development scenes|transcript path"):
            terminology.prepare_source_terminology(plan_path, tmp_path / "output")


    def _assert_document_rejected(self, change):
        tmp_path = self.tmp_path
        plan_path = _plan(tmp_path)
        path = plan_path.parent / "inference-inputs" / terminology.SCENES[0] / "transcript.json"
        document = read_json(path)
        if change == "language":
            document["language"] = "bg"
        elif change == "extra_field":
            document["preferred_translation"] = "forbidden"
        else:
            document["canonical_text"] += " changed"
        write_json(path, document)
        _refresh(plan_path)
        with self.assertRaisesRegex(ValueError, "English-only|Canonical English"):
            terminology.prepare_source_terminology(plan_path, tmp_path / "output")


    def test_unicode_spans_and_record_joins_are_exact(self):
        tmp_path = self.tmp_path
        plan_path = _plan(tmp_path, "Élan's NX-42 repeats. Élan’s NX-42 repeats.")
        plan = read_json(plan_path)
        for scene in plan["scenes"]:
            path = Path(scene["transcript"]["path"])
            document = read_json(path)
            parts = document["canonical_text"].split(" ", 1)
            document["segments"] = [{"text": part} for part in parts]
            write_json(path, document)
        _refresh(plan_path)
        result = terminology.prepare_source_terminology(plan_path, tmp_path / "output")
        ledger = read_json(result / "ledgers" / f"{terminology.SCENES[0]}.json")
        assert len(ledger["source_records"]) == 2
        candidates = {c["normalized_english"]: c for c in ledger["candidates"]}
        assert candidates["élan's"]["surface_forms"] == ["Élan's", "Élan’s"]
        assert [o["char_span"][0] for o in candidates["élan's"]["occurrences"]] == [0, 22]


    def test_short_recurring_candidates_and_cross_scene_lowercase_coverage(self):
        tmp_path = self.tmp_path
        plan_path = _plan(tmp_path, "zorp zorp speaks to Al.")
        plan = read_json(plan_path)
        other_path = Path(plan["scenes"][1]["transcript"]["path"])
        document = read_json(other_path)
        document["text"] = document["canonical_text"] = "al speaks to zorp."
        document["segments"] = [{"text": document["text"]}]
        write_json(other_path, document)
        _refresh(plan_path)
        result = terminology.prepare_source_terminology(plan_path, tmp_path / "output")
        all_candidates = [candidate for path in (result / "ledgers").glob("*.json")
                          for candidate in read_json(path)["candidates"]]
        short = [c for c in all_candidates if c["normalized_english"] == "zorp"]
        assert short and all("recurring_lexical_candidate" in c["categories"] for c in short)
        names = [c for c in all_candidates if c["normalized_english"] == "al"]
        assert len(names) == 5
        assert sum(len(c["occurrences"]) for c in names) == names[0]["corpus_occurrence_count"]
        lowercase = next(c for c in names if c["surface_forms"] == ["al"])
        assert lowercase["occurrences"][0]["category_evidence"] == []
        assert lowercase["occurrences"][0]["selection_basis"] == "corpus_normalized_spelling"


    def test_output_cannot_be_inside_preparation(self):
        tmp_path = self.tmp_path
        plan = _plan(tmp_path)
        with self.assertRaisesRegex(ValueError, "outside the immutable"):
            terminology.prepare_source_terminology(plan, plan.parent / "output")

    def test_holdout_scene_is_rejected(self):
        self._assert_scope_rejected("holdout")

    def test_extra_scene_is_rejected(self):
        self._assert_scope_rejected("extra_scene")

    def test_foreign_transcript_path_is_rejected(self):
        self._assert_scope_rejected("foreign_path")

    def test_other_language_document_is_rejected(self):
        self._assert_document_rejected("language")

    def test_extra_document_field_is_rejected(self):
        self._assert_document_rejected("extra_field")

    def test_changed_canonical_join_is_rejected(self):
        self._assert_document_rejected("canonical_join")


if __name__ == "__main__":
    unittest.main()
