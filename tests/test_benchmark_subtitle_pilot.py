import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.__main__ import main
from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json
from benchmarks.subtitle_pilot import PILOT_SCENES, create_reconstruction_pilot


class SubtitlePilotTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.plan = self.root / 'plan' / 'report.json'
        self.state = self.root / 'execution' / 'state.json'
        self.bindings = {}
        jobs, entries = [], {}
        for sample in PILOT_SCENES:
            source = self.root / 'plan' / 'inference-inputs' / sample / 'transcript.json'
            frozen = source.with_name('units.bounded.json')
            text = 'Meet NORA at 12.'
            write_json(source, {'schema_version': 1, 'kind': 'transcript', 'language': 'en',
                'sample_id': sample, 'canonical_text': text, 'text': text,
                'segments': [{'text': text, 'start': 2.0, 'end': 5.0}]})
            span = {'recognition_id': 'r1', 'recognition_index': 0, 'json_pointer': '/segments/0',
                'canonical_char_span': [0, len(text)], 'recognition_char_span': [0, len(text)],
                'text': text, 'timing': {'kind': 'subtitle_cue', 'start_seconds': 2.0, 'end_seconds': 5.0}}
            unit = {'unit_id': 'u1', 'text': text, 'owned_char_span': [0, len(text)],
                    'source_ids': ['r1'], 'source_spans': [span]}
            write_json(frozen, {'schema_version': 1, 'kind': 'frozen_translation_units', 'language': 'en',
                'canonical_text': text, 'transcript_sha256': sha256_file(source), 'units': [unit]})
            run = self.root / 'plan' / 'runs' / sample
            candidate = run / 'translation.bg.json'
            write_json(candidate, {'schema_version': 1, 'kind': 'translation', 'source_language': 'en',
                'language': 'bg', 'source_transcript_sha256': sha256_file(source),
                'units': [{'unit_id': 'u1', 'source_text': text, 'text': 'Нора е на 12.  ',
                    'raw_output': 'Нора е на 12.  ', 'source_ownership': {'owned_char_span': [0, len(text)],
                        'source_spans': [span]}}]})
            manifest = self.root / 'samples' / sample / 'manifest.json'
            write_json(manifest, {'schema_version': 1, 'artifacts': {'audio': {
                'path': 'inference/audio.wav', 'sha256': 'audiohash'}}})
            job_id = sample + '--eurollm-bounded'
            job = {'job_id': job_id, 'sample_id': sample, 'condition': 'eurollm-bounded',
                   'backend': 'eurollm', 'strategy': 'bounded', 'route': 'direct', 'target_language': 'bg'}
            jobs.append(job)
            entries[job_id] = {'status': 'complete', 'binding': {'run_path': str(run), 'run_id': sample,
                'artifacts': {'translation.bg.json': file_identity(candidate)}}}
            self.bindings[job_id] = {'run_id': sample, 'candidate': file_identity(candidate),
                'frozen_units': file_identity(frozen), 'transcript': file_identity(source),
                'model': {'observed_settings': {'model_dtype': 'float16', 'quantization': {
                    'load_in_4bit': True, 'bnb_4bit_quant_type': 'nf4', 'bnb_4bit_use_double_quant': True,
                    'bnb_4bit_compute_dtype': 'float16'}}},
                'english_lineage': {'sample_manifest': file_identity(manifest),
                    'reviewed_english_source': {'path': str(self.root / 'references' / sample / 'en.json')},
                    'input_identity': {'audio_sha256': 'audiohash', 'clip_duration_seconds': 90.0}}}
        write_json(self.plan, {'schema_version': 1, 'kind': 'translation_benchmark_preparation',
                              'status': 'prepared_no_inference', 'jobs': jobs})
        write_json(self.plan.parent / 'manifest.json', {'schema_version': 1,
            'kind': 'translation_preparation_manifest', 'files': {'report.json': sha256_file(self.plan)}})
        write_json(self.state, {'schema_version': 1, 'kind': 'translation_execution_state',
                              'plan': file_identity(self.plan), 'jobs': entries})

    def run_pilot(self, **kwargs):
        def bound(plan, job_id, run):
            return copy.deepcopy(self.bindings[job_id])
        with (patch('benchmarks.subtitle_pilot._validate_saved_binding') as validate,
              patch('benchmarks.subtitle_pilot.bind_prepared_translation', side_effect=bound),
              patch('subprocess.Popen', side_effect=AssertionError('No inference/audio execution'))):
            result = create_reconstruction_pilot(self.plan, self.state, kwargs.pop('output_root', self.root / 'drafts'), **kwargs)
        return result, validate

    def test_saved_pilot_content_formatting_identity_and_no_reference_reads(self):
        original = {path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        # No original reviewed reference exists; only the explicitly frozen English is read.
        destination, validate = self.run_pilot()
        self.assertEqual(validate.call_count, 3)
        report = read_json(destination / 'report.json')
        self.assertEqual(len(report['scenes']), 3)
        self.assertFalse(report['inference_performed'])
        self.assertFalse(report['references_used_as_alignment_inputs'])
        self.assertFalse(report['publication_eligible'])
        for scene in report['scenes']:
            self.assertTrue(scene['display_reversible'])
            self.assertTrue(scene['content_coverage']['exactly_once_in_original_order'])
            detail = read_json(Path(scene['artifact']['path']))
            core = detail['reconstruction']
            self.assertIsNone(core['units'][0]['draft_cues'][0]['display'])
            self.assertEqual(detail['display']['reconstruction_id'], core['reconstruction_id'])
            self.assertEqual(detail['display']['cues'][0]['display']['raw_text'], 'Нора е на 12.  ')
            self.assertTrue((destination / (scene['sample_id'] + '.md')).is_file())
        self.assertEqual(original, {path: path.read_bytes() for path in original})
        self.assertNotEqual(destination, self.run_pilot()[0])

    def test_wrong_state_plan_and_pending_runs_rejected(self):
        state = read_json(self.state)
        state['plan']['sha256'] = '0' * 64
        write_json(self.state, state)
        with self.assertRaisesRegex(ValueError, 'exact immutable'):
            self.run_pilot()
        state['plan'] = file_identity(self.plan)
        state['jobs'][PILOT_SCENES[0] + '--eurollm-bounded']['status'] = 'pending'
        write_json(self.state, state)
        with self.assertRaisesRegex(ValueError, 'completed saved runs'):
            self.run_pilot()

    def test_wrong_candidate_and_precision_are_rejected(self):
        identifier = PILOT_SCENES[0] + '--eurollm-bounded'
        self.bindings[identifier]['candidate']['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'explicit run binding'):
            self.run_pilot()
        path = Path(self.bindings[identifier]['candidate']['path'])
        self.bindings[identifier]['candidate'] = file_identity(path)
        self.bindings[identifier]['model']['observed_settings']['quantization']['bnb_4bit_quant_type'] = 'fp4'
        with self.assertRaisesRegex(ValueError, 'NF4'):
            self.run_pilot()

    def test_sample_and_output_isolation(self):
        for selected in ([], ['black-mirror-01'], [PILOT_SCENES[0], PILOT_SCENES[0]]):
            with self.subTest(selected=selected), self.assertRaisesRegex(ValueError, 'authorized development'):
                self.run_pilot(sample_ids=selected)
        for root in (self.plan.parent, self.state.parent, self.root / 'samples' / PILOT_SCENES[0]):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, 'outside original'):
                self.run_pilot(output_root=root)
        destination, _ = self.run_pilot(sample_ids=[PILOT_SCENES[1]], formatting_configuration={'max_line_chars': 8})
        self.assertEqual(len(read_json(destination / 'report.json')['scenes']), 1)

    def test_cli_dispatch_is_cpu_only_and_passes_readability_policy(self):
        with (patch('benchmarks.subtitle_pilot.create_reconstruction_pilot', return_value=Path('fresh')) as create,
              patch('subprocess.Popen', side_effect=AssertionError('No execution')),
              redirect_stdout(io.StringIO())):
            self.assertEqual(main(['subtitle-reconstruct-pilot', '--plan', 'plan', '--state', 'state',
                '--output-root', 'new', '--sample-id', 'severance-01', '--max-line-chars', '40',
                '--min-gap-seconds', '0.1']), 0)
        create.assert_called_once_with(Path('plan'), Path('state'), Path('new'),
            sample_ids=['severance-01'], formatting_configuration={'max_line_chars': 40, 'min_gap_seconds': 0.1})
        with (patch('benchmarks.source_terminology.prepare_source_terminology', return_value=Path('fresh')) as prepare,
              redirect_stdout(io.StringIO())):
            self.assertEqual(main(['source-terminology-prepare', '--plan', 'plan', '--output-root', 'new']), 0)
        prepare.assert_called_once_with(Path('plan'), Path('new'))
