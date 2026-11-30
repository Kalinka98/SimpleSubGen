"""Saved-evidence English regression identity and isolation contracts."""

import builtins
import copy
import io
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.aligned_subtitles import export_draft_srt
from benchmarks.alignment_pilot import SCENES
from benchmarks.ambiguity_regression import (
    NEW_CONDITION, REFINEMENT_CONDITION, STRICT_CONDITION, _accepted_predictions,
    _saved_scenes, _validate_preservation, create_ambiguity_regression,
    create_regression_phrase_predictions, main,
)
from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json
from benchmarks.hierarchical_subtitles import reconstruct_hierarchical
from benchmarks.phrase_pilot import _phrase_inputs
from tests.test_benchmark_hierarchical_subtitles import fixture, native_words


class AmbiguityRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(self.unlock)
        self.history = self.root / 'immutable-history'
        self.history.mkdir()
        self.index = self.root / 'acoustic-index' / 'report.json'
        write_json(self.index, {'schema_version': 1, 'kind': 'synthetic_acoustic_index'})
        self.control = self.history / 'report.json'
        self.output = self.root / 'data/benchmarks/phase51-20261130'
        self.rows, self.cores, self.acoustics = [], {}, {}
        for sample in SCENES:
            inputs = self.root / 'inference-inputs' / sample
            inputs.mkdir(parents=True)
            identities = {}
            for key in ('candidate', 'transcript', 'frozen_units'):
                path = inputs / (key + '.json')
                write_json(path, {'schema_version': 1, 'sample_id': sample})
                identities[key] = file_identity(path)
            core, proposals = fixture('Stay.', 'Остани.', [(0, 0)])
            core['translation_identity'] = identities['candidate']
            acoustic = native_words(core)
            native = self.root / 'native' / (sample + '.json')
            write_json(native, {'schema_version': 1, 'words': acoustic['words']})
            acoustic['identity'] = file_identity(native)
            strict = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
            binding = {**identities, 'english_lineage': {'input_identity': core['audio_identity']}}
            scene = self.history / (sample + '.json')
            write_json(scene, {'schema_version': 1, 'kind': 'hierarchical_saved_subtitle_scene',
                'sample_id': sample, 'condition': STRICT_CONDITION, 'binding': binding,
                'reconstruction': strict, 'export': export_draft_srt(strict),
                'acoustic_artifact': acoustic['identity']})
            self.rows.append({'sample_id': sample, 'condition': STRICT_CONDITION,
                              'evidence': file_identity(scene)})
            self.cores[sample], self.acoustics[sample] = core, acoustic
        write_json(self.control, {'schema_version': 1, 'kind': 'hierarchical_subtitle_pilot',
            'acoustic_index': file_identity(self.index), 'scenes': self.rows})
        self.refresh_manifest()

    def unlock(self):
        for path in self.root.rglob('*'):
            if path.is_dir():
                path.chmod(0o755)
            elif path.is_file():
                path.chmod(0o644)

    def refresh_manifest(self):
        write_json(self.history / 'manifest.json', {'schema_version': 1, 'files': {
            path.name: sha256_file(path) for path in self.history.iterdir()
            if path.is_file() and path.name != 'manifest.json'}})

    def load(self):
        with (patch('benchmarks.ambiguity_regression._acoustic_inputs',
                    return_value=({}, copy.deepcopy(self.acoustics))),
              patch('benchmarks.subtitle_reconstruction.reconstruct_translation',
                    side_effect=lambda candidate, *_args, **_kwargs: copy.deepcopy(self.cores[candidate['sample_id']]))):
            return _saved_scenes(self.control, self.index)

    def create(self, output=None):
        def core(candidate, *_args, **_kwargs):
            return copy.deepcopy(self.cores[candidate['sample_id']])
        with (chdir(self.root),
              patch('benchmarks.ambiguity_regression._acoustic_inputs',
                    return_value=({}, copy.deepcopy(self.acoustics))),
              patch('benchmarks.subtitle_reconstruction.reconstruct_translation', side_effect=core),
              patch('benchmarks.ambiguity_timing.reconstruct_ambiguity_aware',
                    side_effect=lambda strict, _: copy.deepcopy(strict)) as common,
              patch('benchmarks.anchor_refinement.refine_saved_anchors',
                    side_effect=lambda strict, _: copy.deepcopy(strict)) as local,
              patch('subprocess.Popen', side_effect=AssertionError('No inference or media execution'))):
            result = create_ambiguity_regression(self.control, self.index, output or self.output)
        self.assertEqual(common.call_count, 5)
        self.assertEqual(local.call_count, 5)
        return result

    def test_exact_five_scene_binding_and_original_source_bytes(self):
        _, _, scenes = self.load()
        self.assertEqual([r['sample_id'] for r in scenes], list(SCENES))
        source = Path(read_json(self.rows[0]['evidence']['path'])['binding']['transcript']['path'])
        source.write_bytes(source.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'path/hash'):
            self.load()

    def test_changed_strict_file_and_acoustic_index_rejected(self):
        scene_path = Path(self.rows[0]['evidence']['path'])
        original = scene_path.read_bytes()
        scene_path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            self.load()
        scene_path.write_bytes(original)
        self.index.write_bytes(self.index.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'exact acoustic index'):
            self.load()

    def test_duplicate_or_missing_development_scene_rejected(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]]):
            report = read_json(self.control)
            report['scenes'] = rows
            write_json(self.control, report)
            self.refresh_manifest()
            with self.subTest(count=len(rows)), self.assertRaisesRegex(ValueError, 'Exactly one'):
                self.load()

    def test_scene_text_and_acoustic_artifact_mismatch_rejected(self):
        path = Path(self.rows[0]['evidence']['path'])
        original = read_json(path)
        for mutate in (lambda scene: scene['reconstruction']['units'][0].update(target_text='different'),
                       lambda scene: scene['acoustic_artifact'].update(sha256='f' * 64)):
            scene = copy.deepcopy(original)
            mutate(scene)
            write_json(path, scene)
            report = read_json(self.control)
            report['scenes'][0]['evidence'] = file_identity(path)
            write_json(self.control, report)
            self.refresh_manifest()
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.load()

    def test_fresh_immutable_outputs_preserve_all_inputs_and_no_reference_reads(self):
        originals = {path: sha256_file(path) for path in self.root.rglob('*') if path.is_file()}
        original_open, original_io = builtins.open, io.open

        def checked(original):
            def open_checked(path, *args, **kwargs):
                if isinstance(path, (str, Path)) and any(x in str(path) for x in
                        ('reference-corrections', 'phrase-judgments', 'holdout')):
                    raise AssertionError('References and judgments cannot enter reconstruction')
                return original(path, *args, **kwargs)
            return open_checked

        with (patch('builtins.open', checked(original_open)), patch('io.open', checked(original_io))):
            first, second = self.create(), self.create()
        self.assertNotEqual(first, second)
        self.assertEqual(originals, {path: sha256_file(path) for path in originals})
        report = read_json(first / 'report.json')
        self.assertFalse(report['new_model_execution'])
        self.assertFalse(report['evaluation_judgments_used_in_reconstruction'])
        self.assertEqual(len(report['scenes']), 15)
        self.assertEqual(set(report['corpus']), {STRICT_CONDITION, NEW_CONDITION, REFINEMENT_CONDITION})
        self.assertEqual(report['corpus'][NEW_CONDITION]['timed_character_delta'], 0)
        for name, digest in read_json(first / 'manifest.json')['files'].items():
            self.assertEqual(sha256_file(first / name), digest)
        for coverage_path in first.glob('*.coverage.json'):
            coverage = read_json(coverage_path)
            self.assertEqual(coverage['legacy_exporter_timing_basis'], 'provisional_source_subtitle_display_cues')
            self.assertNotEqual(coverage['timing_basis'], coverage['legacy_exporter_timing_basis'])
            self.assertEqual(coverage['source_timing_kind'], 'forced_alignment_estimate')
        self.assertEqual(first.stat().st_mode & 0o777, 0o555)

    def test_output_isolation(self):
        with self.assertRaisesRegex(ValueError, 'fresh Phase 5.1 storage'):
            self.create(self.history / 'new-output')

    def test_partial_phrase_cues_are_unscored_not_fabricated(self):
        scene = read_json(self.rows[0]['evidence']['path'])
        unit = scene['reconstruction']['units'][0]
        rows, unresolved = _accepted_predictions(unit)
        self.assertEqual(len(rows), 1)
        self.assertEqual(unresolved, [])
        cue = unit['draft_cues'][0]
        cue['translation_char_span'][1] -= 1
        rows, unresolved = _accepted_predictions(unit)
        self.assertEqual(rows, [])
        self.assertEqual(unresolved, [cue['cue_id']])

    def test_independent_raw_provenance_and_native_evidence_validation(self):
        scene = read_json(self.rows[0]['evidence']['path'])
        strict = scene['reconstruction']
        acoustic = self.acoustics[SCENES[0]]
        for mutate in (
                lambda draft: draft['units'][0].update(raw_output='silently corrected'),
                lambda draft: draft['units'][0]['draft_cues'][0]['timing'].update(target_word_timestamps=[1]),
                lambda draft: draft['units'][0]['draft_cues'][0]['timing']['native_source_word_records'][0].update(end_seconds=8)):
            candidate = copy.deepcopy(strict)
            mutate(candidate)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                _validate_preservation(strict, candidate, acoustic)

    def packet(self):
        path = self.root / 'evaluation-packet' / 'inputs.json'
        pairs = []
        for row in self.rows:
            for unit in read_json(row['evidence']['path'])['reconstruction']['units']:
                pairs.append(_phrase_inputs(unit, row['sample_id']))
        write_json(path, {'schema_version': 1, 'kind': 'frozen_phrase_inputs', 'pairs': pairs})
        write_json(path.parent / 'input-manifest.json', {'schema_version': 1,
                   'files': {path.name: sha256_file(path)}})
        return path

    def test_separate_prediction_export_binds_packet_and_preserves_primary_paths(self):
        report = self.create() / 'report.json'
        packet = self.packet()
        with chdir(self.root):
            first = create_regression_phrase_predictions(report, packet, self.output)
            second = create_regression_phrase_predictions(report, packet, self.output)
        self.assertNotEqual(first, second)
        predictions = read_json(first / 'predictions.json')
        self.assertFalse(predictions['evaluation_labels_used'])
        self.assertEqual(predictions['input_packet']['sha256'], sha256_file(packet))
        self.assertEqual(len(predictions['conditions']['saved_primary_path']), 5)
        self.assertEqual(predictions['conditions']['strict_timed_regions'],
                         predictions['conditions']['ambiguity_timed_regions'])
        self.assertEqual(predictions['unscorable_partial_phrase_cues'], [])
        for identity in predictions['artifact_identities']:
            self.assertEqual(sha256_file(identity['path']), identity['sha256'])

    def test_changed_evaluation_packet_content_rejected_even_with_new_manifest(self):
        report = self.create() / 'report.json'
        packet = self.packet()
        value = read_json(packet)
        value['pairs'][0]['target_text'] = 'A different candidate'
        write_json(packet, value)
        write_json(packet.parent / 'input-manifest.json', {'schema_version': 1,
                   'files': {packet.name: sha256_file(packet)}})
        with chdir(self.root), self.assertRaisesRegex(ValueError, 'exact saved source/target'):
            create_regression_phrase_predictions(report, packet, self.output)

    def test_cli_binds_explicit_inputs_and_rejects_judgments_during_reconstruction(self):
        with (patch('benchmarks.ambiguity_regression.create_ambiguity_regression',
                    return_value=Path('/new/result')) as run, redirect_stdout(io.StringIO())):
            self.assertEqual(main(['reconstruct', '--strict-report', '/old/strict',
                '--acoustic-index', '/old/native', '--output-root', '/new/output']), 0)
        run.assert_called_once_with(Path('/old/strict'), Path('/old/native'), Path('/new/output'))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(['reconstruct', '--strict-report', '/old/strict', '--acoustic-index', '/old/native',
                  '--output-root', '/new/output', '--judgments', '/forbidden'])


if __name__ == '__main__':
    unittest.main()
