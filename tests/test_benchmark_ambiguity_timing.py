"""Reference-free synthetic retained-path and immutable native-evidence tests."""
import builtins
import copy
import re
import unittest
from unittest.mock import patch

from benchmarks.aligned_subtitles import export_draft_srt
from benchmarks.ambiguity_timing import (
    CONFIGURATION, CONFIGURATION_SHA256, METHOD, VERSION, common_envelopes,
    optimize_ambiguity_display, reconstruct_ambiguity_aware,
)
from benchmarks.hierarchical_alignment import _digest as path_digest
from benchmarks.hierarchical_subtitles import reconstruct_hierarchical
from benchmarks.subtitle_formatting import restore_display
from benchmarks.subtitle_reconstruction import _digest
from tests.test_benchmark_display_timing import multilingual
from tests.test_benchmark_hierarchical_subtitles import fixture, native_words


def seal(document):
    document['reconstruction_id'] = _digest({key: value for key, value in document.items()
                                           if key != 'reconstruction_id'})
    return document


def alternate(regions, rank=2):
    return {'rank': rank, 'score': 0.0, 'score_delta_from_first': 0.1,
            'path_identity': path_digest(tuple((*r['source_phrase_range'], *r['target_phrase_range'], r['kind'])
                                              for r in regions)), 'regions': copy.deepcopy(regions)}


def merged(unit, regions):
    value = copy.deepcopy(regions[0])
    for side in ('source', 'target'):
        a = regions[0][side + '_phrase_range'][0]
        b = regions[-1][side + '_phrase_range'][1]
        phrases = unit[side + '_phrases'][a:b]
        value[side + '_phrase_range'] = [a, b]
        value[side + '_phrase_ids'] = [p['phrase_id'] for p in phrases]
        value[side + '_char_span'] = [phrases[0]['char_span'][0], phrases[-1]['char_span'][1]]
        value[side + '_text'] = ''.join(p['text'] for p in phrases)
    value['source_canonical_char_span'] = [unit['owned_source_char_span'][0] + n
                                           for n in value['source_char_span']]
    value['anchor_links'] = [copy.deepcopy(link) for r in regions for link in r['anchor_links']]
    return value


def controlled(*, legacy=False, source='Uno. Due.', target='One. Two.'):
    second = next(index for index, match in enumerate(re.finditer(r'\S+', target))
                  if match.start() > target.index('.'))
    links = [(0, 0), (1, second)]
    if legacy:
        core, proposals = fixture(source, target, links)
        acoustic = native_words(core)
    else:
        core, proposals, acoustic = multilingual(source, target, links)
    proposal = proposals[0]
    proposal['competing_paths'] = [alternate([merged(core['units'][0], proposal['regions'])])]
    for region in proposal['regions']:
        region['ambiguous_in_retained_paths'] = True
    strict = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
    return strict, acoustic


class AmbiguityTimingTests(unittest.TestCase):
    def test_common_cuts_enclose_different_internal_partitions(self):
        strict, _ = controlled()
        unit = strict['units'][0]
        envelopes = common_envelopes(unit, unit['hierarchical_correspondence'])
        self.assertEqual(len(envelopes), 1)
        envelope = envelopes[0]
        self.assertEqual(envelope['start_grid'], [0, 0])
        self.assertEqual(envelope['end_grid'], [2, 2])
        self.assertTrue(envelope['internally_different'])
        self.assertTrue(envelope['all_paths_supported'])
        self.assertEqual([len(path['regions']) for path in envelope['paths']], [2, 1])

    def test_all_supported_enclosure_recovers_one_readable_cue(self):
        strict, acoustic = controlled()
        self.assertEqual(strict['content_coverage']['timed_characters'], 0)
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertEqual(result['version'], VERSION)
        self.assertEqual(result['method'], METHOD)
        self.assertEqual(result['content_coverage']['timed_fraction'], 1)
        self.assertEqual(result['ambiguity_policy']['accepted_enclosures'], 1)
        cue = result['units'][0]['draft_cues'][0]
        self.assertEqual(cue['text'], 'One. Two.')
        self.assertEqual(cue['timing']['start_seconds'], 1.0)
        self.assertEqual(cue['timing']['end_seconds'], 2.5)
        self.assertTrue(cue['internal_boundary_uncertainty'])
        self.assertIsNone(cue['timing']['target_word_timestamps'])
        self.assertEqual(cue['timing']['native_source_word_records'], acoustic['words'])
        self.assertTrue(export_draft_srt(result)['complete_translation_coverage'])

    def test_raw_text_punctuation_repetitions_and_alternatives_preserved(self):
        strict, acoustic = controlled(source='No. No.', target='No.  No.  ')
        before = copy.deepcopy((strict, acoustic))
        result = reconstruct_ambiguity_aware(strict, acoustic)
        unit = result['units'][0]
        self.assertEqual(unit['raw_output'], strict['units'][0]['raw_output'])
        self.assertEqual(unit['hierarchical_correspondence'], strict['units'][0]['hierarchical_correspondence'])
        self.assertEqual(''.join(restore_display(cue['display']) for cue in unit['draft_cues']), 'No.  No.  ')
        self.assertEqual((strict, acoustic), before)

    def test_gap_in_any_path_is_retained_as_uncertainty_not_semantic_error(self):
        core, proposals, acoustic = multilingual('Uno. Due.', 'One. Two.', ((0, 0), (1, 1)))
        gap_path = proposals[0]['competing_paths'][1]
        gap_path['rank'] = 2
        proposals[0]['competing_paths'] = [gap_path]
        for region in proposals[0]['regions']:
            region['ambiguous_in_retained_paths'] = True
        strict = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertEqual(result['ambiguity_policy']['accepted_enclosures'], 0)
        self.assertIn('support gap', result['ambiguity_policy']['decisions'][0]['reasons'][0])
        self.assertIn('does not establish a semantic addition', result['units'][0]['ambiguity_diagnosis'][0]['gap_interpretation'])

    def test_native_boundary_flags_abstain_without_repair(self):
        strict, acoustic = controlled()
        acoustic['words'][0]['flags'] = ['suspicious_boundary']
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertEqual(result['content_coverage']['timed_characters'], 0)
        reasons = result['ambiguity_policy']['decisions'][0]['reasons']
        self.assertTrue(any('Suspicious' in reason for reason in reasons))
        self.assertEqual(result['ambiguity_policy']['decisions'][0]['proposed_timing']['native_source_word_records'][0], acoustic['words'][0])

    def test_long_native_gap_is_not_inferred_silence(self):
        strict, acoustic = controlled()
        acoustic['words'][1].update(start_seconds=4.0, end_seconds=4.5)
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertEqual(result['content_coverage']['timed_characters'], 0)
        self.assertTrue(any('long uncovered' in reason for reason in result['ambiguity_policy']['decisions'][0]['reasons']))

    def test_long_acoustic_envelope_abstains(self):
        strict, acoustic = controlled()
        acoustic['words'][0].update(start_seconds=0.0, end_seconds=5.0)
        acoustic['words'][1].update(start_seconds=5.0, end_seconds=8.0)
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertTrue(any('duration bound' in reason for reason in result['ambiguity_policy']['decisions'][0]['reasons']))

    def test_common_enclosure_too_many_phrases_is_not_force_merged(self):
        core, proposals, acoustic = multilingual('Uno. Due. Tre. Quattro.', 'One. Two. Three. Four.',
                                                 ((0, 0), (1, 1), (2, 2), (3, 3)))
        proposal, unit = proposals[0], core['units'][0]
        regions = copy.deepcopy(proposal['regions'])
        proposal['competing_paths'] = [
            alternate([merged(unit, regions[:2]), merged(unit, regions[2:])]),
            alternate([regions[0], merged(unit, regions[1:3]), regions[3]], rank=3),
        ]
        for region in proposal['regions']:
            region['ambiguous_in_retained_paths'] = True
        strict = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertEqual(result['content_coverage']['timed_characters'], 0)
        self.assertTrue(any('phrase-count bounds' in reason
                            for reason in result['ambiguity_policy']['decisions'][0]['reasons']))

    def test_recovery_overlap_rejects_new_cue_and_preserves_strict_timing(self):
        core, proposals, acoustic = multilingual('Uno. Due. Tre.', 'One. Two. Three.',
                                                 ((0, 0), (1, 1), (2, 2)))
        proposal, unit = proposals[0], core['units'][0]
        regions = copy.deepcopy(proposal['regions'])
        proposal['competing_paths'] = [alternate([merged(unit, regions[:2]), regions[2]])]
        for region in proposal['regions'][:2]:
            region['ambiguous_in_retained_paths'] = True
        acoustic['words'][2].update(start_seconds=2.4, end_seconds=2.9)
        strict = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
        original = copy.deepcopy(strict['units'][0]['draft_cues'][-1]['timing'])
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertTrue(any('overlaps' in reason for reason in result['ambiguity_policy']['decisions'][0]['reasons']))
        self.assertEqual(result['units'][0]['draft_cues'][-1]['timing'], original)
        self.assertEqual(result['content_coverage'], strict['content_coverage'])

    def test_unreadable_two_line_envelope_abstains_without_content_deletion(self):
        strict, acoustic = controlled(target='One ' + 'word ' * 15 + '. Two ' + 'word ' * 15 + '.')
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertEqual(result['content_coverage']['timed_characters'], 0)
        self.assertEqual(result['content_coverage']['target_characters'], len(strict['units'][0]['target_text']))
        self.assertTrue(any('two-line' in reason for reason in result['ambiguity_policy']['decisions'][0]['reasons']))

    def test_reading_speed_must_pass_bounded_display(self):
        strict, acoustic = controlled(target='A very long target. Another long target.')
        acoustic['words'][0].update(start_seconds=1.0, end_seconds=1.1)
        acoustic['words'][1].update(start_seconds=1.1, end_seconds=1.2)
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertEqual(result['content_coverage']['timed_characters'], 0)
        self.assertIn('unreadable after bounded', result['ambiguity_policy']['decisions'][0]['reasons'][0])

    def test_display_bridge_is_explicit_and_native_intervals_unchanged(self):
        strict, acoustic = controlled()
        result = reconstruct_ambiguity_aware(strict, acoustic)
        display = optimize_ambiguity_display(result, acoustic)
        self.assertEqual(display['method'], METHOD + '_bounded_display')
        self.assertEqual(display['version'], VERSION)
        self.assertFalse(display['display_policy_adapter']['legacy_english_identity_bridge'])
        self.assertFalse(display['display_policy_adapter']['native_evidence_modified'])
        self.assertEqual(display['content_coverage'], result['content_coverage'])
        self.assertEqual(display['units'][0]['draft_cues'][0]['timing']['native_source_word_records'], acoustic['words'])
        with self.assertRaises(ValueError):
            optimize_ambiguity_display(display, acoustic)

    def test_legacy_english_bridge_restores_historical_language_contract(self):
        strict, acoustic = controlled(legacy=True)
        result = reconstruct_ambiguity_aware(strict, acoustic)
        display = optimize_ambiguity_display(result, acoustic)
        self.assertEqual(display['content_coverage']['timed_fraction'], 1)
        self.assertTrue(display['display_policy_adapter']['legacy_english_identity_bridge'])
        self.assertNotIn('contract_version', display)
        self.assertNotIn('source_language', display)
        self.assertEqual(display['units'][0]['draft_cues'][0]['timing']['source_timing_kind'], 'forced_alignment_estimate')

    def test_input_reconstruction_identity_is_checked(self):
        strict, acoustic = controlled()
        strict['units'][0]['raw_output'] += ' changed'
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            reconstruct_ambiguity_aware(strict, acoustic)

    def test_changed_alternative_spans_and_path_identity_rejected(self):
        for change in (lambda p: p['competing_paths'][0]['regions'][0].update(target_text='different'),
                       lambda p: p['competing_paths'][0].update(path_identity='0' * 64),
                       lambda p: p['competing_paths'][0]['regions'][0].update(anchor_links=[])):
            strict, acoustic = controlled()
            change(strict['units'][0]['hierarchical_correspondence'])
            seal(strict)
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconstruct_ambiguity_aware(strict, acoustic)

    def test_exact_audio_source_text_language_and_native_word_identities(self):
        for change in (lambda a: a['audio_identity'].update(sha256='0' * 64),
                       lambda a: a.update(canonical_text='Different source'),
                       lambda a: a.update(source_language='en'),
                       lambda a: a['source_identity'].update(sha256='0' * 64),
                       lambda a: a['words'][0].update(source_text='different'),
                       lambda a: a['words'][1].update(word_id=0)):
            strict, acoustic = controlled()
            change(acoustic)
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconstruct_ambiguity_aware(strict, acoustic)

    def test_existing_supported_cues_and_native_evidence_preserved(self):
        core, proposals, acoustic = multilingual('Uno. Due.', 'One. Two.', ((0, 0), (1, 1)))
        strict = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
        result = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertEqual(result['content_coverage'], strict['content_coverage'])
        self.assertEqual([c['timing'] for c in result['units'][0]['draft_cues']],
                         [c['timing'] for c in strict['units'][0]['draft_cues']])

    def test_existing_bounds_cannot_be_repaired_or_reinterpreted(self):
        core, proposals, acoustic = multilingual('Uno.', 'One.', ((0, 0),))
        strict = reconstruct_hierarchical(core, proposals, policy='source_acoustic', acoustic=acoustic)
        timing = strict['units'][0]['draft_cues'][0]['timing']
        timing['start_seconds'] += 0.1
        timing['proposed_source_bounds']['start_seconds'] = timing['start_seconds']
        seal(strict)
        with self.assertRaisesRegex(ValueError, 'unchanged valid native envelope'):
            reconstruct_ambiguity_aware(strict, acoustic)

    def test_deterministic_and_no_file_or_model_access(self):
        strict, acoustic = controlled()
        with patch.object(builtins, 'open', side_effect=AssertionError('No file access')):
            first = reconstruct_ambiguity_aware(strict, acoustic)
            second = reconstruct_ambiguity_aware(strict, acoustic)
        self.assertEqual(first, second)
        self.assertFalse(first['ambiguity_policy']['inference_performed'])
        self.assertFalse(first['ambiguity_policy']['references_or_judgments_used'])

    def test_configuration_hash_frozen_and_no_threshold_override(self):
        self.assertEqual(path_digest(CONFIGURATION), CONFIGURATION_SHA256)
        strict, acoustic = controlled()
        with self.assertRaises(TypeError):
            reconstruct_ambiguity_aware(strict, acoustic, configuration={})
        with patch.dict(CONFIGURATION, {'maximum_enclosing_seconds': 100}):
            with self.assertRaisesRegex(ValueError, 'Frozen'):
                reconstruct_ambiguity_aware(strict, acoustic)


if __name__ == '__main__':
    unittest.main()
