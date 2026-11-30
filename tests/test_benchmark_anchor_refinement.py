"""Saved-anchor refinement checks using synthetic text/native evidence only."""

import builtins
import copy
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.aligned_subtitles import export_draft_srt
from benchmarks.anchor_refinement import (
    CONFIGURATION, CONFIGURATION_SHA256, VERSION, _candidate, _common_blocks,
    _partition, refine_saved_anchors,
)
from benchmarks.subtitle_formatting import DEFAULT_CONFIGURATION, restore_display
from benchmarks.hierarchical_subtitles import reconstruct_hierarchical
from tests.test_benchmark_ambiguity_timing import alternate, merged
from tests.test_benchmark_display_timing import multilingual, strict


def local(source='Uno due.', target='One two.', links=((0, 0), (1, 1))):
    draft, acoustic = strict(source, target, links)
    return draft['units'][0], acoustic


def block(unit, *, paths=None):
    proposal = unit['hierarchical_correspondence']
    return {
        'source_phrase_range': [0, len(unit['source_phrases'])],
        'target_phrase_range': [0, len(unit['target_phrases'])],
        'paths': paths if paths is not None else [proposal['regions']],
    }


def candidate(unit, acoustic, span=None, links=None):
    return _candidate(
        unit, span or [0, len(unit['target_text'])],
        links if links is not None else unit['hierarchical_correspondence']['word_link_evidence'],
        acoustic, 10.0, DEFAULT_CONFIGURATION, 'synthetic:local',
    )


class SavedAnchorCandidateTests(unittest.TestCase):
    def test_version_configuration_hash_and_no_target_times_are_explicit(self):
        expected = hashlib.sha256(json.dumps(
            CONFIGURATION, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
        ).encode()).hexdigest()
        self.assertEqual(CONFIGURATION_SHA256, expected)
        unit, acoustic = local()
        cue, reasons = candidate(unit, acoustic)
        self.assertEqual(reasons, [])
        self.assertEqual(cue['saved_anchor_refinement']['version'], VERSION)
        self.assertIsNone(cue['timing']['target_word_timestamps'])
        self.assertIsNone(cue['saved_anchor_refinement']['target_word_timestamps'])
        self.assertFalse(cue['publication_eligible'])
        self.assertEqual(cue['saved_anchor_refinement']['semantic_status'], 'unverified')

    def test_native_records_and_original_evidence_survive_without_mutation(self):
        unit, acoustic = local()
        before = copy.deepcopy((unit, acoustic))
        cue, _ = candidate(unit, acoustic)
        self.assertEqual(cue['timing']['native_source_word_records'], acoustic['words'])
        self.assertEqual(cue['timing']['source_word_timestamps'], acoustic['words'])
        self.assertEqual(cue['saved_anchor_refinement']['exact_primary_links'],
                         unit['hierarchical_correspondence']['word_link_evidence'])
        self.assertEqual((unit, acoustic), before)
        cue['timing']['native_source_word_records'][0]['tokens'].append(999)
        self.assertEqual((unit, acoustic), before)

    def test_missing_whole_target_phrase_remains_unsupported(self):
        unit, acoustic = local('Uno. Due.', 'One. Invented. Two.', ((0, 0), (1, 2)))
        cue, reasons = candidate(unit, acoustic)
        self.assertIsNone(cue)
        self.assertIn('every intersected target phrase', ' '.join(reasons))
        cues, _ = _partition(unit, block(unit), acoustic, 10.0, DEFAULT_CONFIGURATION)
        self.assertFalse(any('Invented' in cue['text'] for cue in cues))

    def test_empty_anchor_set_never_receives_borrowed_timing(self):
        unit, acoustic = local()
        cue, reasons = candidate(unit, acoustic, links=[])
        self.assertIsNone(cue)
        self.assertIn('No saved primary anchor', reasons[0])

    def test_invalid_native_outer_boundary_abstains_without_repair(self):
        for change in (
            lambda w: w.update(end_seconds=w['start_seconds']),
            lambda w: w.update(flags=['zero_duration']),
            lambda w: w.update(start_seconds=-1.0),
        ):
            with self.subTest(change=change):
                unit, acoustic = local()
                change(acoustic['words'][0])
                before = copy.deepcopy(acoustic)
                cue, reasons = candidate(unit, acoustic)
                self.assertIsNone(cue)
                self.assertIn('boundary', ' '.join(reasons))
                self.assertEqual(acoustic, before)

    def test_long_native_gap_is_not_inferred_to_be_silence(self):
        unit, acoustic = local()
        acoustic['words'][1].update(start_seconds=4.0, end_seconds=4.5)
        cue, reasons = candidate(unit, acoustic)
        self.assertIsNone(cue)
        self.assertIn('no inferred silence', ' '.join(reasons))

    def test_large_envelope_is_rejected_even_for_short_target_text(self):
        unit, acoustic = local()
        acoustic['words'][1].update(start_seconds=9.0, end_seconds=9.5)
        cue, reasons = candidate(unit, acoustic)
        self.assertIsNone(cue)
        self.assertIn('frozen cue duration bound', ' '.join(reasons))

    def test_unreadable_long_word_is_retained_instead_of_shortened(self):
        unit, acoustic = local('Uno.', 'x' * 90, ((0, 0),))
        before = copy.deepcopy(unit)
        cue, reasons = candidate(unit, acoustic)
        self.assertIsNone(cue)
        self.assertIn('frozen line profile', ' '.join(reasons))
        self.assertEqual(unit, before)

    def test_short_interval_expansion_cannot_hide_extreme_reading_speed(self):
        unit, acoustic = local('Uno.', 'abcdefghij ' * 6, ((0, 0),))
        acoustic['words'][0].update(start_seconds=1.0, end_seconds=1.05)
        cue, reasons = candidate(unit, acoustic)
        self.assertIsNone(cue)
        self.assertIn('maximum bounded display extension', ' '.join(reasons))

    def test_partial_group_uses_global_source_offset_without_target_word_times(self):
        unit, acoustic = local()
        offset = 37
        unit['owned_source_char_span'] = [offset, offset + len(unit['source_text'])]
        for record in unit['source_records']:
            record['canonical_char_span'] = [n + offset for n in record['canonical_char_span']]
        for word in acoustic['words']:
            word['canonical_char_span'] = [n + offset for n in word['canonical_char_span']]
        before = copy.deepcopy(acoustic)
        cue, reasons = candidate(unit, acoustic)
        self.assertEqual(reasons, [])
        self.assertEqual(cue['timing']['source_canonical_char_spans'], [[37, 45]])
        self.assertEqual(cue['saved_anchor_refinement']['source_char_span'], [0, 8])
        self.assertEqual(cue['timing']['native_source_word_records'], before['words'])
        self.assertIsNone(cue['timing']['target_word_timestamps'])


class SavedAnchorPartitionTests(unittest.TestCase):
    def test_crossing_links_block_internal_cut_without_selecting_convenient_subset(self):
        unit, acoustic = local('Uno. Due.', 'One. Two.', ((0, 1), (1, 0)))
        cues, diagnostic = _partition(unit, block(unit), acoustic, 10.0, DEFAULT_CONFIGURATION)
        self.assertEqual(diagnostic['cut_evidence'], [])
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]['translation_char_span'], [0, len(unit['target_text'])])
        self.assertEqual(len(cues[0]['saved_anchor_refinement']['exact_primary_links']), 2)

    def test_ordered_links_provide_uncertain_source_cut_bounds(self):
        unit, acoustic = local('Uno. Due.', 'One. Two.', ((0, 0), (1, 1)))
        _, diagnostic = _partition(unit, block(unit), acoustic, 10.0, DEFAULT_CONFIGURATION)
        self.assertEqual(diagnostic['cut_evidence'], [{
            'target_char_boundary': 5,
            'uncertain_source_char_bounds': [4, 5],
            'crossing_primary_links': 0,
            'original_target_phrase_edge': True,
            'original_source_record_edges': [],
        }])

    def test_internal_word_cut_requires_original_phrase_or_source_record_boundary(self):
        unit, acoustic = local()
        _, diagnostic = _partition(unit, block(unit), acoustic, 10.0, DEFAULT_CONFIGURATION)
        self.assertEqual(diagnostic['cut_evidence'], [])
        first, second = [copy.deepcopy(unit['source_records'][0]) for _ in range(2)]
        first['canonical_char_span'] = [0, 3]
        second['canonical_char_span'] = [4, 8]
        unit['source_records'] = [first, second]
        _, diagnostic = _partition(unit, block(unit), acoustic, 10.0, DEFAULT_CONFIGURATION)
        self.assertEqual(diagnostic['cut_evidence'], [{
            'target_char_boundary': 4,
            'uncertain_source_char_bounds': [3, 4],
            'crossing_primary_links': 0,
            'original_target_phrase_edge': False,
            'original_source_record_edges': [3],
        }])

    def test_source_only_region_in_any_retained_path_prevents_enclosure(self):
        unit, acoustic = local()
        gap = {'kind': 'source_only', 'source_phrase_range': [0, 1], 'target_phrase_range': [0, 0]}
        proposal = block(unit, paths=[unit['hierarchical_correspondence']['regions'], [gap]])
        cues, diagnostic = _partition(unit, proposal, acoustic, 10.0, DEFAULT_CONFIGURATION)
        self.assertEqual(cues, [])
        self.assertIn('Source-only gap', next(iter(diagnostic['rejection_counts'])))

    def test_repeated_words_keep_every_occurrence_and_evidence(self):
        unit, acoustic = local('Si si si.', 'Yes yes yes.', ((0, 0), (1, 1), (2, 2)))
        cues, diagnostic = _partition(unit, block(unit), acoustic, 10.0, DEFAULT_CONFIGURATION)
        self.assertEqual(''.join(cue['text'] for cue in cues), 'Yes yes yes.')
        self.assertEqual(diagnostic['new_timed_characters'], 12)
        links = cues[0]['saved_anchor_refinement']['exact_primary_links']
        self.assertEqual([link['source_word_index'] for link in links], [0, 1, 2])
        self.assertEqual([link['target_word_index'] for link in links], [0, 1, 2])

    def test_partition_is_deterministic_and_preserves_input_bytes(self):
        unit, acoustic = local('Uno due tre.', 'One two three.', ((0, 0), (1, 1), (2, 2)))
        before = copy.deepcopy((unit, acoustic))
        first = _partition(unit, block(unit), acoustic, 10.0, DEFAULT_CONFIGURATION)
        second = _partition(unit, block(unit), acoustic, 10.0, DEFAULT_CONFIGURATION)
        self.assertEqual(first, second)
        self.assertEqual((unit, acoustic), before)

    def test_common_blocks_keep_alternative_gap_evidence(self):
        primary = [
            {'kind': 'supported_correspondence', 'source_phrase_range': [0, 1], 'target_phrase_range': [0, 1]},
            {'kind': 'supported_correspondence', 'source_phrase_range': [1, 2], 'target_phrase_range': [1, 2]},
        ]
        alternative = [
            {'kind': 'target_only', 'source_phrase_range': [0, 0], 'target_phrase_range': [0, 1]},
            {'kind': 'supported_correspondence', 'source_phrase_range': [0, 2], 'target_phrase_range': [1, 2]},
        ]
        proposal = {'regions': primary, 'competing_paths': [{'regions': alternative}]}
        before = copy.deepcopy(proposal)
        blocks = _common_blocks(proposal)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]['source_phrase_range'], [0, 2])
        self.assertEqual(blocks[0]['target_phrase_range'], [0, 2])
        self.assertEqual(blocks[0]['paths'][1][0]['kind'], 'target_only')
        self.assertEqual(proposal, before)


class SavedAnchorPublicWorkflowTests(unittest.TestCase):
    def four_phrase_control(self, *, clip_edge=False):
        core, proposals, acoustic = multilingual(
            'Uno. Due. Tre. Quattro.', 'One. Two. Three. Four.',
            ((0, 0), (1, 1), (2, 2), (3, 3)),
        )
        unit, proposal = core['units'][0], proposals[0]
        regions = proposal['regions']
        proposal['competing_paths'] = [
            alternate([merged(unit, regions[:2]), merged(unit, regions[2:])]),
            alternate([regions[0], merged(unit, regions[1:3]), regions[3]], rank=3),
        ]
        for region in regions:
            region['ambiguous_in_retained_paths'] = True
        if clip_edge:
            for index, word in enumerate(acoustic['words']):
                word.update(start_seconds=index * 0.1, end_seconds=(index + 1) * 0.1)
        return reconstruct_hierarchical(
            core, proposals, policy='source_acoustic', acoustic=acoustic,
        ), acoustic

    def test_new_local_recovery_uses_bounded_anchors_and_retains_competing_paths(self):
        draft, acoustic = self.four_phrase_control()
        before = copy.deepcopy((draft, acoustic))
        self.assertEqual(draft['content_coverage']['timed_characters'], 0)
        result = refine_saved_anchors(draft, acoustic)
        self.assertEqual(result['content_coverage']['timed_fraction'], 1.0)
        cue = result['units'][0]['draft_cues'][0]
        self.assertIn('saved_anchor_refinement', cue)
        self.assertEqual(cue['saved_anchor_refinement']['common_enclosure']['retained_paths'],
                         [draft['units'][0]['hierarchical_correspondence']['regions'],
                          *[path['regions'] for path in draft['units'][0]['hierarchical_correspondence']['competing_paths']]])
        self.assertEqual(cue['timing']['native_source_word_records'], acoustic['words'])
        self.assertEqual(cue['timing']['immutable_acoustic_bounds'],
                         {'start_seconds': 1.0, 'end_seconds': 4.5})
        self.assertIsNone(cue['timing']['target_word_timestamps'])
        self.assertEqual((draft, acoustic), before)

    def test_new_local_cue_is_withdrawn_if_actual_display_constraints_fail(self):
        draft, acoustic = self.four_phrase_control(clip_edge=True)
        result = refine_saved_anchors(draft, acoustic)
        self.assertEqual(result['content_coverage']['timed_characters'], 0)
        self.assertEqual(result['unresolved_content'][0]['text'], 'One. Two. Three. Four.')
        self.assertIn('actual bounded-display readability',
                      ' '.join(result['unresolved_content'][0]['abstention_reasons']))
        self.assertNotIn('One.', export_draft_srt(result)['srt'])

    def test_complete_control_content_native_records_and_display_roundtrip(self):
        source, target = 'Uno due.', '\tOne  two.  '
        draft, acoustic = strict(source, target, ((0, 0), (1, 1)))
        before = copy.deepcopy((draft, acoustic))
        result = refine_saved_anchors(draft, acoustic)
        cues = result['units'][0]['draft_cues']
        self.assertEqual(''.join(cue['text'] for cue in cues), target)
        self.assertEqual(''.join(restore_display(cue['display']) for cue in cues), target)
        self.assertEqual(result['content_coverage']['missing_characters'], 0)
        self.assertEqual(result['content_coverage']['duplicated_characters'], 0)
        self.assertTrue(result['content_coverage']['exactly_once_in_original_order'])
        self.assertEqual((draft, acoustic), before)
        self.assertEqual(cues[0]['timing']['native_source_word_records'], acoustic['words'])
        self.assertIsNone(cues[0]['timing']['target_word_timestamps'])
        self.assertFalse(export_draft_srt(result)['publication_eligible'])

    def test_unsupported_phrase_remains_in_unresolved_sidecar(self):
        draft, acoustic = strict('Uno. Due.', 'One. Invented. Two.', ((0, 0), (1, 2)))
        result = refine_saved_anchors(draft, acoustic)
        exported = export_draft_srt(result)
        self.assertNotIn('Invented', exported['srt'])
        self.assertIn('Invented', ''.join(row['text'] for row in exported['unresolved_content']))
        self.assertEqual(result['content_coverage']['target_characters'], len('One. Invented. Two.'))

    def test_public_workflow_is_deterministic(self):
        draft, acoustic = strict('Uno due.', 'One two.', ((0, 0), (1, 1)))
        first = refine_saved_anchors(draft, acoustic)
        self.assertEqual(first, refine_saved_anchors(draft, acoustic))
        self.assertFalse(first['anchor_refinement']['reference_or_judgment_inputs'])
        self.assertFalse(first['anchor_refinement']['model_execution_performed'])

    def test_no_reference_files_or_heavy_inference_imports(self):
        draft, acoustic = strict('Uno due.', 'One two.', ((0, 0), (1, 1)))
        original = builtins.__import__
        forbidden = ('torch', 'transformers', 'faster_whisper', 'ctranslate2',
                     'sentence_transformers', 'benchmarks.phrase_evaluation')

        def guarded(name, *args, **kwargs):
            if any(name == item or name.startswith(item + '.') for item in forbidden):
                raise AssertionError('CPU reconstruction imported forbidden dependency: ' + name)
            return original(name, *args, **kwargs)

        with patch('builtins.__import__', side_effect=guarded), \
                patch.object(Path, 'read_text', side_effect=AssertionError('Unexpected file input')), \
                patch.object(Path, 'read_bytes', side_effect=AssertionError('Unexpected file input')):
            result = refine_saved_anchors(draft, acoustic)
        self.assertEqual(result['content_coverage']['timed_fraction'], 1.0)

    def test_exact_control_identity_is_required(self):
        draft, acoustic = strict('Uno due.', 'One two.', ((0, 0), (1, 1)))
        draft['units'][0]['target_text'] += ' changed'
        with self.assertRaises(ValueError):
            refine_saved_anchors(draft, acoustic)


if __name__ == '__main__':
    unittest.main()
