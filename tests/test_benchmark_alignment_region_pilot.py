import copy
import os
import socket
import tempfile
import unittest
from contextlib import ExitStack, chdir
from pathlib import Path
from unittest.mock import Mock, patch

from benchmarks.alignment_pilot import REVISION, _read_report
from benchmarks.alignment_region_pilot import run_region_comparison
from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json
from benchmarks.multilingual_alignment import words_with_offsets


class AlignmentRegionPilotTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / 'data' / 'benchmarks' / 'regional'
        self.packet = self.root / 'data' / 'benchmarks' / 'frozen' / 'input.json'
        self.report = self.root / 'data' / 'benchmarks' / 'whole' / 'report.json'
        self.acquisition = self.root / 'data' / 'benchmarks' / 'checkpoint' / 'acquisition.json'
        self.environment = self.root / 'data' / 'benchmarks' / 'runtime' / 'environment.json'
        self.forbidden = self.root / 'data' / 'benchmarks' / 'references' / 'synthetic.json'
        write_json(self.forbidden, {'schema_version': 1, 'text': 'SYNTHETIC FORBIDDEN EVALUATION'})
        model = self.acquisition.with_name('model.bin')
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b'NOT A MODEL; MUST NEVER BE EXECUTED')
        write_json(self.acquisition, {'schema_version': 1, 'repository': 'google-bert/bert-base-multilingual-cased',
                                     'revision': REVISION, 'files': [{'name': 'model.bin', 'sha256': sha256_file(model)}]})
        write_json(self.environment, {'schema_version': 1, 'distributions': [{'name': 'synthetic-dependency', 'version': '1.2.3'}]})
        self.pair = {'pair_id': 'severance-01--u000001', 'unit_id': 'u000001',
                     'source_text': 'A zero one two.', 'target_text': 'а нула едно две.'}
        packet = {'schema_version': 1, 'kind': 'multilingual_alignment_inputs',
                  'plan': {'path': str(self.root / 'plan.json')}, 'state': {'path': str(self.root / 'state.json')},
                  'pairs': [self.pair]}
        write_json(self.packet, packet)
        evidence = {'tokenization': {side: {'words': words_with_offsets(self.pair[side + '_text'])}
                                     for side in ('source', 'target')}}
        write_json(self.report, {'schema_version': 1, 'kind': 'multilingual_alignment_pilot',
                                 'inputs': file_identity(self.packet), 'model_acquisition': file_identity(self.acquisition),
                                 'environment': file_identity(self.environment), 'pairs': [{**self.pair, 'evidence': evidence}]})
        self.manifest()
        self.report_sha256 = sha256_file(self.report)
        self.region = {'region_id': 'r000001', 'source_text': 'one two.', 'target_text': 'нула едно',
                       'source_char_span': [7, 15], 'target_char_span': [2, 11],
                       'source_word_indices': [2, 3], 'target_word_indices': [1, 2],
                       'whole_group_links': {'mutual_argmax': [[2, 1], [3, 2]], 'itermax': [[2, 1], [2, 2], [3, 2]]}}
        self.proposal = {'pair_identity': {'pair_id': self.pair['pair_id']}, 'proposals': [self.region]}
        self.local_evidence = {'tokenization': {side: {'words': words_with_offsets(self.region[side + '_text'])}
                                               for side in ('source', 'target')},
                               'methods': {'mutual_argmax': {'word_links': [{'source_word_index': 0, 'target_word_index': 0},
                                                                           {'source_word_index': 1, 'target_word_index': 0}]},
                                           'itermax': {'word_links': [{'source_word_index': 0, 'target_word_index': 0},
                                                                    {'source_word_index': 1, 'target_word_index': 1}]}}}
        self.aligner = Mock()
        self.aligner.load_telemetry = {'seconds': 0.001, 'synthetic': True}
        self.aligner.align_pair.return_value = self.local_evidence

    def manifest(self):
        write_json(self.report.parent / 'manifest.json', {'schema_version': 1, 'files': {'report.json': sha256_file(self.report)}})

    def execute(self, *, version='1.2.3', output=None, proposal_error=None):
        with ExitStack() as stack:
            stack.enter_context(chdir(self.root))
            stack.enter_context(patch.dict(os.environ, {}, clear=False))
            stack.enter_context(patch('benchmarks.alignment_region_pilot._bound_inputs',
                                      side_effect=lambda path: (read_json(path), [])))
            stack.enter_context(patch('benchmarks.subtitle_pilot._safe_output', side_effect=lambda root, *args: root.resolve()))
            stack.enter_context(patch('benchmarks.alignment_region_pilot.importlib.metadata.version', return_value=version))
            stack.enter_context(patch('benchmarks.alignment_regions.propose_regions',
                                      return_value=copy.deepcopy(self.proposal), side_effect=proposal_error))
            self.loader = stack.enter_context(patch('benchmarks.multilingual_alignment.OfflineMultilingualAligner', return_value=self.aligner))
            stack.enter_context(patch('subprocess.Popen', side_effect=AssertionError('No external execution')))
            return run_region_comparison(self.report, output or self.output)

    def test_frozen_packet_report_pairs_checkpoint_environment_and_asset_changes_are_rejected_before_loading(self):
        cases = [(self.packet, 'input packet changed'), (self.acquisition, 'checkpoint/environment identity'),
                 (self.environment, 'checkpoint/environment identity'), (self.acquisition.with_name('model.bin'), 'checkpoint file changed')]
        for path, message in cases:
            before = path.read_bytes()
            try:
                path.write_bytes(before + b'\n')
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                    self.execute()
                self.loader.assert_not_called()
            finally:
                path.write_bytes(before)
        report = read_json(self.report)
        report['pairs'][0]['source_text'] = 'A different source'
        write_json(self.report, report)
        self.manifest()
        with self.assertRaisesRegex(ValueError, 'differs from original frozen pairs'):
            self.execute()
        self.loader.assert_not_called()

    def test_authorized_checkpoint_revision_and_actual_environment_are_required_even_after_rebinding(self):
        original = read_json(self.acquisition)
        for field, value in [('repository', 'other/checkpoint'), ('revision', '0' * 40)]:
            modified = {**original, field: value}
            write_json(self.acquisition, modified)
            report = read_json(self.report)
            report['model_acquisition'] = file_identity(self.acquisition)
            write_json(self.report, report)
            self.manifest()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'authorized checkpoint/revision'):
                self.execute()
            self.loader.assert_not_called()
        write_json(self.acquisition, original)
        report['model_acquisition'] = file_identity(self.acquisition)
        write_json(self.report, report)
        self.manifest()
        with self.assertRaisesRegex(ValueError, 'unchanged pinned CPU environment'):
            self.execute(version='0.0.0')
        self.loader.assert_not_called()

    def test_proposals_are_frozen_before_model_load_and_runtime_denies_judgments_and_network(self):
        calls = []

        def load():
            files = list(self.output.glob('*/inputs.json'))
            self.assertEqual(len(files), 1)
            frozen = read_json(files[0])
            self.assertEqual(frozen['pairs'], [self.proposal])
            self.assertFalse(frozen['selection_uses_evaluation_judgments'])
            self.assertEqual(frozen['whole_group_report']['sha256'], self.report_sha256)
            for operation in (lambda: self.forbidden.read_text(),
                              lambda: socket.create_connection(('127.0.0.1', 1))):
                with self.assertRaises(PermissionError):
                    operation()
            calls.append('loaded_after_freeze')

        self.aligner.load.side_effect = load
        destination = self.execute()
        self.assertEqual(calls, ['loaded_after_freeze'])
        self.aligner.align_pair.assert_called_once_with(self.region['source_text'], self.region['target_text'])
        self.loader.assert_called_once_with(self.acquisition.parent, model_revision=REVISION, threads=4)
        report = _read_report(destination / 'report.json', 'alignment_region_comparison')
        self.assertFalse(report['evaluation_or_reference_inputs'])
        self.assertFalse(report['subtitle_drafts_changed'])
        self.assertEqual(report['frozen_proposals']['sha256'], sha256_file(destination / 'inputs.json'))
        for filename, digest in report['implementation_sha256'].items():
            self.assertEqual(sha256_file(destination / 'runtime-sources' / filename), digest)

    def test_local_links_and_character_offsets_map_to_original_words_without_selecting_winners(self):
        destination = self.execute()
        report = read_json(destination / 'report.json')
        region = report['regions'][0]
        mutual = region['comparisons']['mutual_argmax']
        self.assertEqual(mutual['regional_links_in_original_word_indices'], [[2, 1], [3, 1]])
        self.assertEqual((mutual['retained_links'], mutual['removed_links'], mutual['added_links']), (1, 1, 1))
        iteration = region['comparisons']['itermax']
        self.assertEqual(iteration['regional_links_in_original_word_indices'], [[2, 1], [3, 2]])
        self.assertEqual((iteration['retained_links'], iteration['removed_links'], iteration['added_links']), (2, 1, 0))
        self.assertFalse(mutual['correctness_assessed'])
        self.assertEqual(region['region'], self.region)
        whole = read_json(self.report)['pairs'][0]['evidence']
        for side in ('source', 'target'):
            for token, index in zip(region['regional_evidence']['tokenization'][side]['words'], self.region[side + '_word_indices'], strict=True):
                self.assertEqual([n + self.region[side + '_char_span'][0] for n in token['char_span']],
                                 whole['tokenization'][side]['words'][index]['char_span'])

    def test_invalid_regional_offsets_or_word_counts_are_rejected_without_completed_reports(self):
        original = copy.deepcopy(self.local_evidence)
        for count_error in (False, True):
            changed = copy.deepcopy(original)
            if count_error:
                changed['tokenization']['source']['words'].pop()
            else:
                changed['tokenization']['source']['words'][0]['char_span'][0] += 1
            self.aligner.align_pair.return_value = changed
            with self.subTest(count_error=count_error), self.assertRaisesRegex(ValueError, 'Regional (tokenizer offsets|word indices)'):
                self.execute()
        self.assertEqual(list(self.output.glob('*/report.json')), [])
        self.assertEqual(len(list(self.output.glob('*/inputs.json'))), 2)

    def test_unique_revisions_preserve_historical_bytes_and_proposal_errors_stop_before_loading(self):
        before = {path: sha256_file(path) for path in self.root.rglob('*') if path.is_file()}
        first, second = self.execute(), self.execute()
        self.assertNotEqual(first, second)
        self.assertEqual(before, {path: sha256_file(path) for path in before})
        with self.assertRaisesRegex(ValueError, 'whole-group run'):
            self.execute(output=self.report.parent / 'forbidden')
        self.loader.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'synthetic invalid proposal'):
            self.execute(proposal_error=ValueError('synthetic invalid proposal'))
        self.loader.assert_not_called()
        self.assertEqual(len(list(self.output.glob('*/inputs.json'))), 2)


if __name__ == '__main__':
    unittest.main()
