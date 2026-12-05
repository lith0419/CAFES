"""The two registered model providers share one scientific request contract."""

import copy
import unittest

from pyscf_agent.providers.libdmet.dmet import validate_dmet_model_request
from pyscf_agent.providers.libdmet2.model_contracts import validate_model_dmet_request
from tests.pyscf_agent.test_libdmet_dmet import _ring_spec, _square_spec, _periodic_honeycomb_spec


def parity_cases():
    for reference in ('restricted', 'unrestricted'):
        for solver in ('fci', 'ccsd', 'block2_dmrg'):
            for mode in ('finite_graph', 'translational'):
                for interacting in (False, True):
                    options = {'reference': reference, 'impurity_solver': solver,
                               'execution_mode': mode, 'interacting_bath': interacting}
                    options.update(impurity_shape=[2] if mode == 'translational' else [])
                    if mode == 'finite_graph':
                        options['impurity_size'] = 2
                    yield f'{reference}-{solver}-{mode}-{interacting}', _ring_spec(8, 2), options
    for counts in ([2, 2], [5, 3], [3, 5]):
        spec = _ring_spec(8, 2)
        spec['nelec'] = counts
        yield 'filling-' + str(counts), spec, {'impurity_shape': [2]}
    for seed in ('pm', 'af', 'fm', 'cdw'):
        spec = _ring_spec(8, 2)
        if seed == 'fm':
            spec['nelec'] = [5, 3]
        yield 'seed-' + seed, spec, {'reference_density_guess': seed, 'impurity_shape': [2]}
    for smearing in ({}, {'beta': 100, 'smearing': True}, {'beta': 1000, 'smearing': False}):
        yield 'smearing-' + str(smearing), _ring_spec(8, 2), {'impurity_solver_options': smearing}
    for preset in ('square', 'honeycomb'):
        spec = _square_spec(4, 4) if preset == 'square' else _periodic_honeycomb_spec(4, 4)
        yield preset, spec, {'impurity_shape': [1, 2]}
    for selector in (
        {'fragment_definition': 'primitive_cell'},
        {'fragment_definition': 'cell_shape', 'impurity_shape': [1, 2]},
        {'fragments': [{'fragment_id': 'a', 'site_ids': [0, 1]}, {'fragment_id': 'b', 'site_ids': [2, 3]}]},
        {'fragment_definition': 'site_count', 'impurity_size': 2},
    ):
        spec = _periodic_honeycomb_spec(2, 2) if 'primitive_cell' in selector.values() or 'cell_shape' in selector.values() else _ring_spec(4, 2)
        yield 'fragment-' + str(selector), spec, {'execution_mode': 'finite_graph', **selector}
    yield 'hexagons', _periodic_honeycomb_spec(3, 3), {'fragment_definition': 'honeycomb_hexagon'}
    graph = _ring_spec(6, 2)
    graph['boundary'] = 'open'
    graph['bonds'].pop()
    graph['sites'][0]['epsilon'] = .3
    graph['sites'][2]['U'] = 3.
    for index, bond in enumerate(graph['bonds']):
        bond['effective_t'] = bond['t'] = -.8 - .1 * index
        bond['effective_V'] = bond['V'] = .2 + .05 * index
    yield 'inhomogeneous-open-uv', graph, {'impurity_size': 2}


class ModelContractParityTests(unittest.TestCase):
    def test_all_legacy_request_families_have_identical_validation_and_resolution(self):
        for name, spec, options in parity_cases():
            with self.subTest(case=name):
                old = validate_dmet_model_request(spec, options)
                new = validate_model_dmet_request(spec, options)
                self.assertEqual(new, old)
                self.assertFalse(new[0], (name, new[0]))

    def test_invalid_requests_keep_existing_scientific_boundaries(self):
        for options in ({'nroots': 2}, {'unknown': True}, {'reference': 'restricted'},
                        {'execution_mode': 'finite_graph'}, {'impurity_shape': [3]},
                        {'execution_mode': 'finite_graph', 'impurity_site_ids': [0, 1]}):
            spec = _ring_spec(8, 2)
            spec['nelec'] = [5, 3]
            with self.subTest(options=options):
                self.assertEqual(validate_model_dmet_request(copy.deepcopy(spec), options),
                                 validate_dmet_model_request(spec, options))
                self.assertTrue(validate_model_dmet_request(spec, options)[0])


if __name__ == '__main__':
    unittest.main()
