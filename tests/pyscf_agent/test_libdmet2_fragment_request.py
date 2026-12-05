from __future__ import annotations

import copy
import unittest

from pyscf_agent.backend.periodic.solver import validate_periodic_task
from pyscf_agent.contracts import task_spec_from_dict, task_spec_to_dict
from pyscf_agent.providers.libdmet2.contracts import validate_periodic_dmet_request


def _request():
    return {
        'task_type': 'periodic',
        'method': {'name': 'hf', 'restricted': True},
        'system': {'spin': 0},
        'analysis': {'outputs': ['energy']},
        'periodic': {
            'structure_text': 'He cell\n1.0\n5 0 0\n0 5 0\n0 0 5\nHe\n1\nDirect\n0 0 0\n',
            'basis': 'gth-szv', 'pseudo': 'gth-pade',
            'kmesh': [1, 1, 1], 'density_fitting_method': 'gdf', 'exxdiv': 'none',
        },
        'solver': {'name': 'dmet'},
        'embedding': {
            'enabled': True, 'provider': 'libdmet2', 'localization_method': 'iao_pao',
        },
    }


def _fragments():
    return [
        {'fragment_id': 'a', 'label': 'First fragment', 'orbital_indices': [0, 2]},
        {'fragment_id': 'b', 'label': 'Second fragment', 'orbital_indices': [1, 3]},
    ]


class LibDMET2FragmentRequestTests(unittest.TestCase):
    def test_omitted_or_empty_fragments_remain_pending_orbital_preparation(self):
        for explicit in (False, True):
            request = _request()
            if explicit:
                request['embedding']['fragments'] = []
            with self.subTest(explicit=explicit):
                task = task_spec_from_dict(request)
                self.assertEqual(task.embedding.fragments, [])
                validate_periodic_dmet_request(task)

    def test_multiple_fragments_round_trip_without_aliasing_the_request(self):
        request = _request()
        request['embedding']['fragments'] = _fragments()
        request['embedding']['correlated_orbital_indices'] = [0, 1, 2, 3]
        original = copy.deepcopy(request)
        task = task_spec_from_dict(request)
        restored = task_spec_from_dict(task_spec_to_dict(task))
        self.assertEqual(restored.embedding.fragments, _fragments())
        self.assertEqual(restored.embedding.correlated_orbital_indices, [0, 1, 2, 3])
        self.assertEqual(request, original)
        task.embedding.fragments[0]['orbital_indices'].append(9)
        self.assertEqual(request, original)

    def test_invalid_fragment_containers_are_not_replaced_by_default(self):
        for fragments in (None, {}, '', '0,1', 0, [None], [0], [[], _fragments()[0]]):
            request = _request()
            request['embedding']['fragments'] = fragments
            with self.subTest(fragments=fragments), self.assertRaises(ValueError):
                task_spec_from_dict(request)

    def test_invalid_fragment_members_are_not_silently_dropped(self):
        request = _request()
        request['embedding']['fragments'] = [_fragments()[0], None]
        with self.assertRaises(ValueError):
            task_spec_from_dict(request)

    def test_fragment_indices_require_unique_nonnegative_integers(self):
        for indices in (None, [], '0,1', 0, [True], [1.0], ['1'], [-1], [0, 0]):
            request = _request()
            request['embedding']['fragments'] = [{'fragment_id': 'a', 'orbital_indices': indices}]
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                task_spec_from_dict(request)

    def test_explicit_subspace_indices_are_not_coerced_or_deduplicated(self):
        for field in ('correlated_orbital_indices', 'correlated_atom_indices'):
            for values in (None, '0,1', [True], [1.0], ['1'], [-1], [0, 0]):
                request = _request()
                request['embedding'][field] = values
                with self.subTest(field=field, values=values), self.assertRaises(ValueError):
                    task_spec_from_dict(request)

    def test_fragment_identifiers_are_unique_and_nonempty(self):
        for ids in (('same', 'same'), ('a', ''), ('a', '   '), ('a', 0)):
            request = _request()
            request['embedding']['fragments'] = [
                {'fragment_id': ids[0], 'orbital_indices': [0]},
                {'fragment_id': ids[1], 'orbital_indices': [1]},
            ]
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                task_spec_from_dict(request)

    def test_overlap_is_rejected_before_orbital_count_is_known(self):
        request = _request()
        request['embedding']['fragments'] = [
            {'fragment_id': 'a', 'orbital_indices': [0, 1]},
            {'fragment_id': 'b', 'orbital_indices': [1, 2]},
        ]
        with self.assertRaises(ValueError):
            task_spec_from_dict(request)

    def test_unregistered_fragment_fields_are_not_ignored(self):
        for field, value in (('weight', 2), ('multiplicity', 2), ('site_ids', [0]),
                             ('atom_indices', [0]), ('solver', 'ccsd'), ('metadata', {})):
            request = _request()
            request['embedding']['fragments'] = [
                {'fragment_id': 'a', 'orbital_indices': [0], field: value},
            ]
            with self.subTest(field=field), self.assertRaises(ValueError):
                task_spec_from_dict(request)

    def test_legacy_embedding_parsing_is_unchanged(self):
        request = _request()
        request['embedding'].update({
            'provider': 'libdmet', 'correlated_orbital_indices': '0, 1, 1',
            'fragments': [None, {'fragment_id': 'legacy', 'site_ids': [0, 1]}],
        })
        task = task_spec_from_dict(request)
        self.assertEqual(task.embedding.correlated_orbital_indices, [0, 1])
        self.assertEqual(task.embedding.fragments, [{'fragment_id': 'legacy', 'site_ids': [0, 1]}])

    def test_provider_validation_rejects_invalid_raw_or_mutated_fragments(self):
        invalid = [
            None,
            [None],
            [{'fragment_id': 'a', 'orbital_indices': [True]}],
            [{'fragment_id': 'a', 'orbital_indices': [0], 'weight': 2}],
            [{'fragment_id': 'a', 'orbital_indices': [0]},
             {'fragment_id': 'b', 'orbital_indices': [0]}],
        ]
        for fragments in invalid:
            raw = _request()
            task = task_spec_from_dict(raw)
            raw['embedding']['fragments'] = fragments
            task.embedding.fragments = fragments
            for supplied in (raw, task):
                with self.subTest(fragments=fragments, raw=isinstance(supplied, dict)), self.assertRaises(ValueError):
                    validate_periodic_dmet_request(supplied)

    def test_periodic_preflight_rejects_mutated_fragment_and_atom_selectors(self):
        self.assertEqual(validate_periodic_task(task_spec_from_dict(_request())), [])
        for field, value in (
            ('fragments', [{'fragment_id': 'a', 'orbital_indices': [0], 'weight': 2}]),
            ('correlated_atom_indices', [0]),
            ('correlated_orbital_indices', [True]),
        ):
            task = task_spec_from_dict(_request())
            setattr(task.embedding, field, value)
            with self.subTest(field=field):
                errors = validate_periodic_task(task)
                self.assertTrue(errors, 'An invalid libDMET2 selection passed periodic preflight')


if __name__ == '__main__':
    unittest.main()
