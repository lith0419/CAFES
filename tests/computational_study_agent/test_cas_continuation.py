import math
import unittest

from computational_study_agent.adaptive.cas_continuation import (
    CAS_ORBITAL_RESTART_KIND,
    chain_casscf_orbital_continuation,
    chain_casscf_orbital_continuation_in_plan,
)
from computational_study_agent.adaptive.path_diagnostics import SOLUTION_JUMP_KIND, analyze_scan_path
from computational_study_agent.schema import StudyCase


def _case(index, factor, method, ncas=5, solver='fci'):
    request = {'method': method, 'basis': 'cc-pvdz', 'charge': 0, 'spin': 0, 'restricted': True}
    if method == 'casscf':
        request['active_space'] = {'enabled': True, 'ncas': ncas, 'nelecas': 6, 'orbital_indices': list(range(2, 2 + ncas))}
        request['solver'] = {'name': solver, 'options': {}}
    return StudyCase(case_id='case-{0:04d}'.format(index), label=str(factor), request=request,
                     variables={'bond_factor': factor})


def _restart(case):
    return ((case.request.get('solver') or {}).get('options') or {}).get('orbital_restart_manifest')


class CasscfChainTests(unittest.TestCase):
    def test_consecutive_same_space_casscf_points_continue_from_the_previous_point(self):
        cases = [_case(1, 1.5, 'ccsd_t'), _case(2, 1.6, 'casscf'), _case(3, 1.7, 'casscf'), _case(4, 1.8, 'casscf')]
        links = chain_casscf_orbital_continuation(cases)
        self.assertIsNone(_restart(cases[1]))  # segment start keeps its reviewed orbitals
        self.assertEqual(_restart(cases[2]), {'source_case_id': 'case-0002', 'artifact_kind': CAS_ORBITAL_RESTART_KIND})
        self.assertEqual(_restart(cases[3])['source_case_id'], 'case-0003')
        self.assertEqual([link['target_case_id'] for link in links], ['case-0003', 'case-0004'])
        provenance = cases[3].request['solver']['options']['orbital_restart_provenance']
        self.assertEqual((provenance['coordinate'], provenance['source_coordinate_value']), ('bond_factor', 1.7))

    def test_segments_break_at_other_methods_and_active_spaces(self):
        cases = [_case(1, 1.0, 'casscf'), _case(2, 1.1, 'ccsd'), _case(3, 1.2, 'casscf'),
                 _case(4, 1.3, 'casscf', ncas=6), _case(5, 1.4, 'casscf', ncas=6)]
        chain_casscf_orbital_continuation(cases)
        self.assertEqual([_restart(case) is not None for case in cases], [False, False, False, False, True])

    def test_block2_routes_and_non_monotonic_plans_are_left_alone(self):
        block2 = [_case(1, 1.0, 'casscf', solver='block2_dmrg'), _case(2, 1.1, 'casscf', solver='block2_dmrg')]
        self.assertEqual(chain_casscf_orbital_continuation(block2), [])
        unordered = [_case(1, 1.0, 'casscf'), _case(2, 1.2, 'casscf'), _case(3, 1.1, 'casscf')]
        self.assertEqual(chain_casscf_orbital_continuation(unordered), [])
        self.assertTrue(all(_restart(case) is None for case in block2 + unordered))


class PlanChainTests(unittest.TestCase):
    def test_serialized_plan_is_chained_and_rechaining_follows_active_space_changes(self):
        plan = {'system_type': 'molecular', 'cases': [
            {'case_id': c.case_id, 'variables': c.variables, 'request': c.request}
            for c in [_case(1, 1.6, 'ccsd_t'), _case(2, 1.7, 'casscf'), _case(3, 1.8, 'casscf'), _case(4, 1.9, 'casscf')]
        ]}
        self.assertEqual(len(chain_casscf_orbital_continuation_in_plan(plan)), 2)
        self.assertEqual(len(chain_casscf_orbital_continuation_in_plan(plan)), 2)  # idempotent
        plan['cases'][2]['request']['active_space']['ncas'] = 6  # e.g. an expanded space at 1.8
        chain_casscf_orbital_continuation_in_plan(plan)
        restarts = [((item['request'].get('solver') or {}).get('options') or {}).get('orbital_restart_manifest')
                    for item in plan['cases']]
        self.assertEqual(restarts, [None, None, None, None])

    def test_an_explicit_restart_is_preserved(self):
        cases = [_case(1, 1.0, 'casscf'), _case(2, 1.1, 'casscf')]
        cases[1].request['solver']['options']['orbital_restart_manifest'] = '/data/manual.json'
        self.assertEqual(chain_casscf_orbital_continuation(cases), [])
        self.assertEqual(_restart(cases[1]), '/data/manual.json')


def _report(xs, energies, method='casscf'):
    rows = [{'case_id': 'case-{0:04d}'.format(i), 'status': 'succeeded', 'bond_factor': x,
             'final_energy': e, 'method': method} for i, (x, e) in enumerate(zip(xs, energies), start=1)]
    return {'system_type': 'molecular', 'comparison_table': rows,
            'cases': [{'case_id': row['case_id'], 'variables': {'bond_factor': row['bond_factor']}} for row in rows]}


def _morse(x, depth=0.35, a=2.2, x0=1.0):
    return depth * (1.0 - math.exp(-a * (x - x0))) ** 2 - depth


class SolutionJumpDiagnosticsTests(unittest.TestCase):
    def _jumps(self, report):
        return [a for a in analyze_scan_path(report)['anomalies'] if a['kind'] == SOLUTION_JUMP_KIND]

    def test_smooth_curves_are_not_flagged_at_any_grid_spacing(self):
        for step in (0.1, 0.2, 0.3):
            xs = [round(0.8 + step * i, 6) for i in range(int(2.2 / step) + 1)]
            self.assertEqual(self._jumps(_report(xs, [_morse(x) for x in xs])), [], step)

    def test_a_point_on_another_branch_is_flagged(self):
        xs = [round(1.7 + 0.1 * i, 6) for i in range(14)]
        energies = [_morse(x) for x in xs]
        energies[4] += 0.004  # 2.1 on a solution 4 mEh higher
        jumps = self._jumps(_report(xs, energies))
        self.assertEqual(len(jumps), 1)
        self.assertEqual(jumps[0]['target_case_ids'], ['case-0004', 'case-0005', 'case-0006'])
        self.assertAlmostEqual(jumps[0]['transition']['leave_one_out_residual'], 0.004, delta=3e-4)

    def test_a_shift_below_one_kcal_per_mol_is_not_flagged(self):
        xs = [round(1.7 + 0.1 * i, 6) for i in range(14)]
        energies = [_morse(x) for x in xs]
        energies[4] += 0.001
        self.assertEqual(self._jumps(_report(xs, energies)), [])


if __name__ == '__main__':
    unittest.main()
