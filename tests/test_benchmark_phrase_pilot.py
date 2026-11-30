"""Saved-artifact runner contracts with synthetic audio/text; no model execution."""
from __future__ import annotations

import copy
import hashlib
import io
import re
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main, parser
from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json
from benchmarks.phrase_pilot import _acoustic_inputs, _verified, create_phrase_pilot
from tests import test_benchmark_alignment_pilot as _synthetic


class PhrasePilotContracts(unittest.TestCase):
    def setUp(self):
        fixture = _synthetic.AlignmentPilotTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.root = fixture, fixture.root
        saved = read_json(fixture.report_path)
        for pair in saved['pairs']:
            evidence = pair['evidence']
            evidence['input_identity'] = {}
            evidence['similarity'] = {'cosine': [[0.8, 0.1], [0.1, 0.8]]}
            for side in ('source', 'target'):
                text = pair[side + '_text']
                digest = hashlib.sha256(text.encode()).hexdigest()
                evidence['tokenization'][side].update(text=text, utf8_sha256=digest)
                evidence['input_identity'][side + '_utf8_sha256'] = digest
            for method in ('mutual_argmax', 'itermax'):
                for link in evidence['methods'][method]['word_links']:
                    a, b = link['source_word_index'], link['target_word_index']
                    link.update(source_char_span=evidence['tokenization']['source']['words'][a]['char_span'],
                                target_char_span=evidence['tokenization']['target']['words'][b]['char_span'],
                                subword_evidence=[{'source_subword_index': a, 'target_subword_index': b,
                                                  'cosine': 0.8, 'scaled_cosine': 0.9}])
        write_json(fixture.report_path, saved)
        fixture.refresh_report_manifest()
        self.baseline = fixture.create() / 'report.json'
        self.index = self.root / 'acoustic-index' / 'report.json'
        rows = []
        for scene in fixture.scenes:
            sample, binding = scene['sample_id'], scene['binding']
            run = self.root / 'acoustic-runs' / sample
            frozen = read_json(Path(binding['transcript']['path']))
            canonical, words = frozen['canonical_text'], []
            for index, match in enumerate(re.finditer(r'\S+', canonical)):
                segment = frozen['segments'][index]
                words.append({'word_id': index, 'canonical_char_span': list(match.span()),
                    'source_text': match.group(), 'start_seconds': segment['start'],
                    'end_seconds': segment['end'], 'flags': []})
            report = {'schema_version': 1, 'kind': 'source_forced_alignment', 'sample_id': sample,
                'configuration': {'synthetic': True}, 'operational_success': True,
                'transcription_or_translation': False, 'canonical_text': canonical,
                'canonical_text_sha256': hashlib.sha256(canonical.encode()).hexdigest(),
                'frozen_english_identity': binding['transcript'], 'contract': {'audio': scene['audio']},
                'words': words, 'source_hazards': [], 'loading_seconds': 0.01,
                'alignment_seconds': 0.02, 'wall_seconds': 0.03, 'peak_process_rss_bytes': 100}
            report_path = run / 'output' / 'report.json'
            native_path = run / 'output' / 'native-result.json'
            execution_path, worker_path = run / 'execution.json', run / 'worker-source.py'
            write_json(report_path, report)
            write_json(native_path, {'schema_version': 1, 'kind': 'synthetic_native_result', 'words': words})
            write_json(execution_path, {'schema_version': 1, 'status': 'complete', 'resources': {'guard_error': None}})
            worker_path.write_bytes(b'SAME SYNTHETIC WORKER; NEVER EXECUTED')
            write_json(run / 'manifest.json', {'schema_version': 1, 'files': {
                str(p.relative_to(run)): sha256_file(p) for p in run.rglob('*') if p.is_file()}})
            rows.append({'sample_id': sample, 'report': file_identity(report_path),
                'native_result': file_identity(native_path), 'execution': file_identity(execution_path),
                'manifest': file_identity(run / 'manifest.json'), 'actual_worker_snapshot': file_identity(worker_path),
                'frozen_english': binding['transcript'], 'audio': scene['audio']})
        write_json(self.index, {'schema_version': 1, 'kind': 'forced_alignment_source_span_audit',
                               'status': 'complete', 'runs': rows})
        self.refresh_index()
        self.output = self.root / 'data' / 'benchmarks' / 'phase42-20261130'

    def refresh_index(self):
        write_json(self.index.parent / 'manifest.json', {'schema_version': 1,
                   'files': {'report.json': sha256_file(self.index)}})

    def create(self, output=None):
        with (chdir(self.root),
              patch('benchmarks.alignment_pilot._bound_scenes', return_value=({}, copy.deepcopy(self.fixture.scenes))),
              patch('subprocess.Popen', side_effect=AssertionError('Saved runner must not execute inference or media')),
              patch('benchmarks.multilingual_alignment.OfflineMultilingualAligner', side_effect=AssertionError('No model loader'))):
            return create_phrase_pilot(self.fixture.report_path, self.baseline, self.index, output or self.output)

    def test_exact_path_and_hash_required_together(self):
        identity = file_identity(self.index)
        with self.assertRaisesRegex(ValueError, 'path/hash'):
            _verified(self.index.with_name('different.json'), identity)
        self.index.write_bytes(self.index.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'path/hash'):
            _verified(self.index, identity)

    def test_changed_original_alignment_or_frozen_packet_is_rejected(self):
        self.fixture.report_path.write_bytes(self.fixture.report_path.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'identity/manifest'):
            self.create()

    def test_changed_native_artifact_rejected(self):
        index = read_json(self.index)
        native = Path(index['runs'][0]['native_result']['path'])
        native.write_bytes(native.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'path/hash'):
            _acoustic_inputs(self.index)

    def test_duplicate_or_missing_acoustic_scene_rejected(self):
        index = read_json(self.index)
        index['runs'].append(copy.deepcopy(index['runs'][0]))
        write_json(self.index, index)
        self.refresh_index()
        with self.assertRaisesRegex(ValueError, 'Duplicate acoustic'):
            _acoustic_inputs(self.index)

    def test_baseline_must_bind_identical_alignment(self):
        baseline = read_json(self.baseline)
        baseline['alignment']['sha256'] = '0' * 64
        write_json(self.baseline, baseline)
        manifest = read_json(self.baseline.parent / 'manifest.json')
        manifest['files']['report.json'] = sha256_file(self.baseline)
        write_json(self.baseline.parent / 'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'exact same saved alignment'):
            self.create()

    def test_output_cannot_enter_prior_input_directories(self):
        with self.assertRaisesRegex(ValueError, 'fresh Phase 4.2 storage'):
            self.create(self.index.parent / 'unacceptable')

    def test_saved_runner_preserves_inputs_creates_new_revision_and_has_no_reference_io(self):
        originals = {path: sha256_file(path) for path in self.root.rglob('*') if path.is_file()}
        forbidden = self.root / 'operator-bulgarian-references'
        forbidden.mkdir()
        (forbidden / 'reference.json').write_text('NEVER READ THIS SYNTHETIC REFERENCE')
        original_open = io.open

        def guarded_open(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and Path(path).resolve().is_relative_to(forbidden):
                raise AssertionError('Reference material outside the saved-run contract')
            return original_open(path, *args, **kwargs)

        with patch('io.open', guarded_open):
            first, second = self.create(), self.create()
        self.assertNotEqual(first, second)
        self.assertEqual(originals, {path: sha256_file(path) for path in originals})
        report = read_json(first / 'report.json')
        self.assertEqual(len(report['scenes']), 20)
        self.assertFalse(report['publication_eligible'])
        self.assertFalse(report['correspondence_uses_evaluation_inputs'])
        for row in report['scenes']:
            coverage = row['coverage']
            self.assertEqual(coverage['timed_characters'] + coverage['unresolved_characters'], coverage['target_characters'])
        manifest = read_json(first / 'manifest.json')
        for name, digest in manifest['files'].items():
            self.assertEqual(sha256_file(first / name), digest)


class PhrasePilotCliTests(unittest.TestCase):
    def test_explicit_cli_binds_all_three_reports_and_output(self):
        argv = ['phrase-reconstruction', '--alignment-report', '/saved/alignment.json',
                '--baseline-report', '/saved/baselines.json', '--acoustic-index', '/saved/acoustics.json',
                '--output-root', '/new/output']
        with (patch('benchmarks.phrase_pilot.create_phrase_pilot', return_value=Path('/new/result')) as runner,
              redirect_stdout(io.StringIO())):
            self.assertEqual(main(argv), 0)
        runner.assert_called_once_with(Path('/saved/alignment.json'), Path('/saved/baselines.json'),
                                       Path('/saved/acoustics.json'), Path('/new/output'))

    def test_reference_or_judgment_argument_is_not_in_generation_contract(self):
        argv = ['phrase-reconstruction', '--alignment-report', 'a', '--baseline-report', 'b',
                '--acoustic-index', 'c', '--output-root', 'out', '--judgments', 'forbidden']
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(argv)


if __name__ == '__main__':
    unittest.main()
