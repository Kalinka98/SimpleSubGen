import builtins
import copy
import io
import os
import shlex
import socket
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from benchmarks.alignment_pilot import (
    SCENES, _alignment_units, _bound_inputs, _inspection_graph,
    _read_report, create_aligned_drafts, offline_text_runtime,
)
from benchmarks.artifacts import file_identity, read_json, sha256_file, write_json
from benchmarks.multilingual_alignment import words_with_offsets
from benchmarks.subtitle_formatting import restore_display


class AlignmentPilotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.plan = self.root / 'prepared' / 'report.json'
        self.state = self.root / 'execution' / 'state.json'
        write_json(self.plan, {'schema_version': 1, 'kind': 'synthetic_preparation'})
        write_json(self.state, {'schema_version': 1, 'kind': 'synthetic_execution'})
        self.scenes, pairs = [], []
        for scene_index, sample in enumerate(SCENES):
            count = 3 if scene_index == 4 else 2
            source_path = self.root / 'prepared' / sample / 'transcript.json'
            frozen_path = source_path.with_name('units.json')
            candidate_path = self.root / 'runs' / sample / 'translation.bg.json'
            english, target = 'Hello. Goodbye. ', 'Здравей. Довиждане. '
            segments, source_units, target_units = [], [], []
            for number in range(count):
                offset, start = len(english) * number, 1 + number * 9
                spans = []
                for word, local, left, right in [('Hello.', 0, start, start + 2), ('Goodbye.', 7, start + 4, start + 6)]:
                    index = len(segments)
                    segments.append({'text': word, 'start': left, 'end': right})
                    spans.append({'recognition_id': f'r{index}', 'json_pointer': f'/segments/{index}',
                                  'canonical_char_span': [offset + local, offset + local + len(word)],
                                  'recognition_char_span': [0, len(word)], 'text': word,
                                  'timing': {'kind': 'subtitle_cue', 'start_seconds': left, 'end_seconds': right}})
                unit_id = f'u{number + 1:06d}'
                source_units.append({'unit_id': unit_id, 'text': english,
                                     'owned_char_span': [offset, offset + len(english)], 'source_spans': spans})
                target_units.append({'unit_id': unit_id, 'source_text': english, 'text': target,
                                     'raw_output': 'SYNTHETIC RAW ' + target})
            write_json(source_path, {'schema_version': 1, 'kind': 'transcript', 'language': 'en',
                                    'canonical_text': english * count, 'segments': segments})
            write_json(frozen_path, {'schema_version': 1, 'kind': 'frozen_translation_units', 'language': 'en',
                                    'canonical_text': english * count, 'transcript_sha256': sha256_file(source_path),
                                    'units': source_units})
            write_json(candidate_path, {'schema_version': 1, 'kind': 'translation', 'source_language': 'en',
                                       'language': 'bg', 'source_transcript_sha256': sha256_file(source_path),
                                       'units': target_units})
            audio = self.root / 'samples' / sample / 'inference' / 'audio.wav'
            audio.parent.mkdir(parents=True)
            audio.write_bytes(b'SYNTHETIC AUDIO NEVER DECODED')
            binding = {'candidate': file_identity(candidate_path), 'frozen_units': file_identity(frozen_path),
                       'transcript': file_identity(source_path), 'run_id': f'run-{scene_index}',
                       'english_lineage': {'input_identity': {'audio_sha256': sha256_file(audio), 'clip_duration_seconds': 90.0},
                                           'sample_manifest': {'path': str(audio.parent.parent / 'manifest.json')},
                                           'reviewed_english_source': {'path': str(self.root / 'absent-review' / sample / 'en.json')}}}
            scene = {'sample_id': sample, 'job_id': sample + '--eurollm-bounded',
                     'binding': binding, 'audio': file_identity(audio)}
            self.scenes.append(scene)
            for index, unit in enumerate(source_units):
                pairs.append({'pair_id': sample + '--' + unit['unit_id'], 'sample_id': sample,
                              'unit_id': unit['unit_id'], 'source_text': english, 'target_text': target,
                              'translation': binding['candidate'], 'translation_json_pointer': f'/units/{index}/text',
                              'transcript': binding['transcript'], 'frozen_units': binding['frozen_units'],
                              'job_id': scene['job_id'], 'run_id': binding['run_id']})
        self.packet_path = self.root / 'alignment-inputs' / 'input.json'
        write_json(self.packet_path, {'schema_version': 1, 'kind': 'multilingual_alignment_inputs',
                                     'plan': file_identity(self.plan), 'state': file_identity(self.state), 'pairs': pairs})
        self.refresh_packet_manifest()
        self.report_path = self.root / 'alignment-run' / 'report.json'
        report_pairs = []
        for pair in pairs:
            evidence = {'tokenization': {'source': {'words': words_with_offsets(pair['source_text'])},
                                         'target': {'words': words_with_offsets(pair['target_text'])}},
                        'methods': {'mutual_argmax': {'word_links': [{'source_word_index': 0, 'target_word_index': 0, 'cosine': 0.81}]},
                                    'itermax': {'word_links': [{'source_word_index': 0, 'target_word_index': 0, 'cosine': 0.81},
                                                              {'source_word_index': 1, 'target_word_index': 1, 'cosine': 0.79}]}},
                        'subword_evidence': {'source_char_spans': [[0, 3], [3, 6]], 'note': 'synthetic preserved offsets'}}
            report_pairs.append({**pair, 'evidence': evidence})
        write_json(self.report_path, {'schema_version': 1, 'kind': 'multilingual_alignment_pilot',
                                     'inputs': file_identity(self.packet_path), 'pairs': report_pairs})
        self.refresh_report_manifest()

    def refresh_packet_manifest(self):
        write_json(self.packet_path.parent / 'input-manifest.json',
                   {'schema_version': 1, 'files': {'input.json': sha256_file(self.packet_path)}})

    def refresh_report_manifest(self):
        write_json(self.report_path.parent / 'manifest.json',
                   {'schema_version': 1, 'files': {'report.json': sha256_file(self.report_path)}})

    def create(self, **kwargs):
        with (patch('benchmarks.alignment_pilot._bound_scenes', return_value=({}, copy.deepcopy(self.scenes))),
              patch('subprocess.Popen', side_effect=AssertionError('No audio or model execution')),
              patch('benchmarks.multilingual_alignment.OfflineMultilingualAligner', side_effect=AssertionError('No model execution'))):
            return create_aligned_drafts(self.report_path, kwargs.get('output_root', self.root / 'drafts'))

    def test_saved_report_and_frozen_input_hash_changes_are_rejected(self):
        original = self.report_path.read_bytes()
        self.report_path.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'identity/manifest'):
            self.create()
        self.report_path.write_bytes(original)
        self.packet_path.write_bytes(self.packet_path.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'frozen alignment packet changed'):
            self.create()

    def test_manifest_bound_report_pair_mismatch_is_rejected(self):
        report = read_json(self.report_path)
        report['pairs'][0]['source_text'] = 'Different owned source'
        write_json(self.report_path, report)
        self.refresh_report_manifest()
        with self.assertRaisesRegex(ValueError, 'exact saved pair identities'):
            self.create()

    def test_rebound_packet_still_has_to_match_all_eleven_saved_units(self):
        packet = read_json(self.packet_path)
        packet['pairs'][0]['translation_json_pointer'] = '/units/9/text'
        write_json(self.packet_path, packet)
        self.refresh_packet_manifest()
        report = read_json(self.report_path)
        report['inputs'] = file_identity(self.packet_path)
        write_json(self.report_path, report)
        self.refresh_report_manifest()
        with self.assertRaisesRegex(ValueError, 'exact eleven owned'):
            self.create()

    def test_changed_parent_state_identity_is_rejected(self):
        self.state.write_bytes(self.state.read_bytes() + b'\n')
        with patch('benchmarks.alignment_pilot._bound_scenes', side_effect=AssertionError('Stop before lineage lookup')):
            with self.assertRaisesRegex(ValueError, 'plan/state identity changed'):
                _bound_inputs(self.packet_path)

    def test_report_manifest_cannot_reach_outside_its_directory(self):
        outside = self.root / 'outside.json'
        write_json(outside, {'schema_version': 1})
        manifest = read_json(self.report_path.parent / 'manifest.json')
        manifest['files']['../outside.json'] = sha256_file(outside)
        write_json(self.report_path.parent / 'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            _read_report(self.report_path, 'multilingual_alignment_pilot')

    def test_adapter_preserves_character_offsets_methods_and_original_similarity(self):
        pairs = read_json(self.report_path)['pairs']
        before = copy.deepcopy(pairs)
        adapted = _alignment_units(pairs)
        self.assertEqual(pairs, before)
        self.assertEqual(len(adapted), 11)
        for pair, unit in zip(pairs, adapted, strict=True):
            self.assertEqual(unit['source_tokens'], pair['evidence']['tokenization']['source']['words'])
            self.assertEqual(unit['target_tokens'], pair['evidence']['tokenization']['target']['words'])
            self.assertEqual(unit['original_evidence'], pair['evidence'])
            self.assertEqual(unit['alignments'], {'mutual_argmax': [[0, 0]], 'itermax': [[0, 0], [1, 1]]})
            for token in unit['target_tokens']:
                self.assertEqual(unit['target_text'][slice(*token['char_span'])], token['text'])

    def test_partial_and_complete_srt_sidecars_bind_exact_bytes_and_every_target_character(self):
        originals = {path: sha256_file(path) for path in self.root.rglob('*') if path.is_file()}
        destination = self.create()
        report = _read_report(destination / 'report.json', 'aligned_subtitle_draft_pilot')
        self.assertEqual(len(report['scenes']), 10)
        self.assertFalse(report['model_execution'])
        self.assertFalse(report['evaluation_judgments_used'])
        self.assertFalse(report['publication_eligible'])
        self.assertEqual(originals, {path: sha256_file(path) for path in originals})
        for row in report['scenes']:
            coverage = read_json(Path(row['coverage_sidecar']['path']))
            scene = read_json(Path(row['evidence']['path']))
            srt = Path(row['srt']['path'])
            self.assertEqual(coverage['srt']['sha256'], sha256_file(srt))
            self.assertEqual(coverage['evidence']['sha256'], sha256_file(Path(row['evidence']['path'])))
            self.assertEqual(coverage['coverage'], row['coverage'])
            self.assertEqual(scene['reconstruction']['translation_identity'], row['translation'])
            self.assertFalse(coverage['publication_eligible'])
            for unit in scene['reconstruction']['units']:
                self.assertEqual(''.join(c['text'] for c in unit['draft_cues']), unit['target_text'])
                self.assertEqual(''.join(restore_display(c['display']) for c in unit['draft_cues']), unit['target_text'])
                self.assertEqual(unit['raw_output'], 'SYNTHETIC RAW ' + unit['target_text'])
            if row['method'] == 'mutual_argmax':
                self.assertEqual(coverage['coverage']['status'], 'partial_inspectable_draft')
                self.assertFalse(coverage['complete_translation_coverage'])
                self.assertTrue(coverage['unresolved_content'])
                self.assertNotIn('Довиждане.', srt.read_text())
            else:
                self.assertEqual(coverage['coverage']['status'], 'complete_timed_draft')
                self.assertTrue(coverage['complete_translation_coverage'])
                self.assertEqual(coverage['unresolved_content'], [])
                self.assertIn('Довиждане.', srt.read_text())
            argv = row['inspection_argv']
            self.assertEqual(argv[:4], ['ffplay', '-autoexit', '-f', 'lavfi'])
            self.assertIn('d=90.000000', argv[4])
            self.assertIn('[out0]', argv[4])
            self.assertIn('[out1]', argv[4])
            self.assertIn('amovie=', argv[4])
            script = destination / (row['sample_id'] + '.' + row['method'] + '.inspect.sh')
            self.assertEqual(shlex.split(script.read_text().splitlines()[-1])[1:], argv)

    def test_draft_output_is_a_new_revision_and_cannot_enter_alignment_history(self):
        self.assertNotEqual(self.create(), self.create())
        with self.assertRaisesRegex(ValueError, 'historical alignment run'):
            self.create(output_root=self.report_path.parent / 'forbidden')

    def test_inspection_graph_discloses_partial_or_complete_coverage_with_audio_and_video(self):
        for status, label in [('partial_inspectable_draft', 'PARTIAL'), ('complete_timed_draft', 'COMPLETE')]:
            graph = _inspection_graph(Path('/audio/scene.wav'), Path('/draft/scene.srt'), 90,
                                      {'status': status, 'timed_characters': 23, 'target_characters': 60})
            self.assertIn('EXPERIMENTAL ' + label, graph)
            self.assertIn('23/60 characters timed', graph)
            self.assertIn('color=c=black', graph)
            self.assertIn('d=90.000000', graph)
            self.assertIn("subtitles=filename='/draft/scene.srt'[out0]", graph)
            self.assertIn("amovie=filename='/audio/scene.wav'[out1]", graph)
        for path in ("bad'path", 'bad:path', 'bad,path', 'bad[path', 'bad\\path', 'bad\npath'):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'metacharacters'):
                _inspection_graph(Path(path), Path('/safe.srt'), 90, {'status': 'unresolved_only', 'timed_characters': 0, 'target_characters': 5})


class OfflineTextGuardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.allowed = self.root / 'data' / 'benchmarks' / 'allowed' / 'input.json'
        self.reference = self.root / 'data' / 'benchmarks' / 'unrelated' / 'reference.json'
        self.allowed.parent.mkdir(parents=True)
        self.reference.parent.mkdir(parents=True)
        self.allowed.write_text('allowed synthetic source')
        self.reference.write_text('synthetic forbidden reference')

    def test_allowed_input_and_nonbenchmark_runtime_files_are_readable(self):
        runtime = self.root / 'model.bin'
        runtime.write_bytes(b'synthetic model file')
        with chdir(self.root), offline_text_runtime([self.allowed]):
            self.assertEqual(self.allowed.read_text(), 'allowed synthetic source')
            self.assertEqual(runtime.read_bytes(), b'synthetic model file')
            descriptor = os.open(self.allowed, os.O_RDONLY)
            os.close(descriptor)

    def test_unrelated_benchmark_and_reference_opens_are_denied_through_all_apis(self):
        with chdir(self.root), offline_text_runtime([self.allowed]):
            for opener in (builtins.open, io.open, lambda path: os.open(path, os.O_RDONLY), lambda path: Path(path).read_text()):
                for value in (self.reference, os.fsencode(self.reference)):
                    if opener.__name__ == '<lambda>' and isinstance(value, bytes):
                        continue
                    with self.subTest(opener=opener, value=value), self.assertRaises(PermissionError):
                        opener(value)

    def test_symlink_and_directory_relative_native_opens_cannot_bypass_guard(self):
        link = self.allowed.parent / 'symlink.json'
        link.symlink_to(self.reference)
        descriptor = os.open(self.reference.parent, os.O_RDONLY)
        try:
            with chdir(self.root), offline_text_runtime([self.allowed.parent]):
                with self.assertRaises(PermissionError):
                    link.read_text()
                with self.assertRaisesRegex(PermissionError, 'Directory-relative'):
                    os.open('reference.json', os.O_RDONLY, dir_fd=descriptor)
        finally:
            os.close(descriptor)

    def test_socket_connect_connect_ex_create_connection_and_datagrams_are_denied(self):
        # Call the installed blockers directly: no socket allocation or network
        # permission is necessary to test the model runtime's Python contract.
        with chdir(self.root), offline_text_runtime([self.allowed]):
            for call in (lambda: socket.socket.connect(None, ('127.0.0.1', 1)),
                         lambda: socket.socket.connect_ex(None, ('127.0.0.1', 1)),
                         lambda: socket.create_connection(('127.0.0.1', 1)),
                         lambda: socket.socket.sendto(None, b'x', ('127.0.0.1', 1))):
                with self.assertRaisesRegex(PermissionError, 'offline'):
                    call()

    def test_all_open_and_network_functions_are_restored_after_runtime_error(self):
        def functions():
            return (builtins.open, io.open, os.open, socket.socket.connect, socket.socket.connect_ex,
                    socket.create_connection, socket.socket.sendto)
        before = functions()
        with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
            with chdir(self.root), offline_text_runtime([self.allowed]):
                raise RuntimeError('synthetic failure')
        self.assertEqual(functions(), before)
        self.assertEqual(self.reference.read_text(), 'synthetic forbidden reference')


if __name__ == '__main__':
    unittest.main()
