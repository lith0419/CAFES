#!/usr/bin/env python

from __future__ import annotations

import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is present with PySCF in normal test envs
    np = None

from pyscf_agent.contracts import ActiveSpaceSpec, SCNEVPT2Spec
from pyscf_agent.providers import close_temporary_scf_checkpoint
from pyscf_agent.backend.correlation.chemical_valence import chemical_valence_targets
from pyscf_agent.backend.correlation.molecular import build_molecular_correlation_risk
from pyscf_agent.backend.correlation.active_space_selection import (
    evaluate_active_space_candidates,
    recommend_active_space_candidate,
)
from pyscf_agent.backend.correlation.active_space import (
    _compact_chemical_avas_projection,
    _unique_projection_mapping,
)
from pyscf_agent.backend.correlation.strong import (
    _natural_orbital_summary,
    build_correlation_diagnostics,
    build_scf_stability_summary,
    propose_active_space,
    run_cas_method,
)


class FakeMol:
    def ao_labels(self, fmt=False):  # pylint: disable=unused-argument
        return [
            (0, 'H', '1s', ''),
            (1, 'H', '1s', ''),
            (2, 'H', '1s', ''),
            (3, 'H', '1s', ''),
        ]


class FakeMeanField:
    def __init__(self):
        self.mol = FakeMol()
        self.mo_energy = [-1.0, -0.2, 0.25, 1.0]
        self.mo_occ = [2.0, 2.0, 0.0, 0.0]
        self.mo_coeff = np.eye(4)
        self.converged = True

    def spin_square(self):
        return 0.0


class FakeMP2:
    def __init__(self):
        self.t2 = np.zeros((2, 2, 2, 2))
        self.t2[1, 1, 0, 0] = 0.12

    def make_rdm1(self):
        return np.diag([1.99, 1.45, 0.55, 0.01])


class FakeCCSD:
    def __init__(self, amplitude=0.12):
        self.t1 = np.array([[amplitude, 0.0], [0.0, 0.0]])
        self.t2 = np.zeros((2, 2, 2, 2))
        self.converged = True

    def make_rdm1(self):
        return np.diag([1.98, 1.42, 0.58, 0.02])


@unittest.skipIf(np is None, 'numpy is required for active-space audit tests')
class ActiveSpaceAuditTests(unittest.TestCase):
    def test_chemical_valence_targets_preserve_transition_metal_d_and_s_manifolds(self):
        class ChromiumMol:
            natm = 2
            charge = 0

            @staticmethod
            def atom_symbol(index):
                return ('Cr', 'Cr')[index]

            @staticmethod
            def ao_labels(fmt=False):  # pylint: disable=unused-argument
                return [
                    (0, 'Cr', '3d', 'xy'),
                    (0, 'Cr', '4s', ''),
                    (0, 'Cr', '4p', 'x'),
                    (1, 'Cr', '3d', 'xy'),
                    (1, 'Cr', '4s', ''),
                ]

        targets = chemical_valence_targets(ChromiumMol())

        self.assertEqual(targets['primary_targets'], ['Cr 3d', 'Cr 4s'])
        self.assertEqual(targets['elements']['Cr']['primary_shells'], ['3d', '4s'])
        self.assertEqual(targets['primary_orbital_count'], 12)
        self.assertEqual(targets['primary_electron_count'], 12)

    def test_chemical_avas_projection_compacts_weak_split_partners(self):
        avas_mo = np.eye(6)
        projection = np.zeros((6, 3))
        projection[1, 0] = np.sqrt(0.10)
        projection[2, 1] = np.sqrt(0.90)
        projection[3, 2] = np.sqrt(0.80)

        compact_mo, ncas, nelecas, active_start, metadata = _compact_chemical_avas_projection(
            avas_mo,
            projection,
            ncas=3,
            nelecas=4,
            active_column_start=1,
            target_summary={
                'primary_orbital_count': 2,
                'primary_electron_count': 2,
            },
            spin=0,
        )

        self.assertEqual(ncas, 2)
        self.assertEqual(nelecas, 2)
        self.assertEqual(active_start, 2)
        self.assertEqual(metadata['status'], 'applied')
        self.assertEqual(metadata['removed_occupied_active_indices'], [0])
        self.assertTrue(np.allclose(compact_mo, np.eye(6)))

    def test_projection_mapping_assigns_distinct_canonical_orbitals(self):
        projection = np.asarray([
            [0.9, 0.8],
            [0.7, 0.1],
            [0.0, 0.0],
        ])

        mapping = _unique_projection_mapping(projection)

        self.assertEqual(len(mapping), 2)
        self.assertEqual(len({item[1] for item in mapping}), 2)

    def test_mp2_natural_occupations_and_t2_build_active_space_audit(self):
        active_space = ActiveSpaceSpec(
            enabled=True,
            selection_method='occupation_window',
            occupation_window=(0.02, 1.98),
        )

        proposal = propose_active_space(
            FakeMeanField(),
            active_space,
            post_hf=FakeMP2(),
            localization_method='boys',
        )

        self.assertEqual(proposal['orbital_indices'], [1, 2])
        self.assertEqual(proposal['ncas'], 2)
        self.assertEqual(proposal['nelecas'], 2)
        self.assertFalse(proposal['approved'])
        audit = proposal['audit']
        self.assertEqual(audit['orbital_index_basis'], 'canonical_mo')
        self.assertEqual(audit['natural_orbital_status'], 'available')
        self.assertEqual(audit['localization_method'], 'boys')
        self.assertEqual(audit['selected_candidate_method'], 'merged')
        candidate_methods = [item['method'] for item in audit['candidate_active_spaces']]
        self.assertEqual(set(candidate_methods), {
            'manual',
            'uno',
            'chemical_valence',
            'evidence_expanded',
            'frontier_fallback',
            'avas',
            'merged',
        })
        reviewable_sizes = [
            item['ncas']
            for item in audit['candidate_active_spaces']
            if item.get('status') in ('available', 'mapping_ambiguous')
        ]
        self.assertEqual(reviewable_sizes, sorted(reviewable_sizes))
        candidates = {item['method']: item for item in audit['candidate_active_spaces']}
        self.assertEqual(candidates['avas']['status'], 'not_requested')
        self.assertEqual(candidates['merged']['orbital_indices'], [1, 2])
        self.assertTrue(audit['ncas_nelecas_consistency']['consistent'])
        selected = {row['index']: row for row in audit['selected_orbitals']}
        self.assertIn('mp2_natural_occupation_window', ';'.join(selected[1]['selection_reasons']))
        self.assertIn('t2_supplement', ';'.join(selected[1]['selection_reasons']))
        self.assertAlmostEqual(selected[1]['t2_importance'], 0.12)
        self.assertTrue(selected[1]['atom_contributions'])
        self.assertEqual(audit['manual_approval']['status'], 'requires_user_review')

    def test_nonphysical_mp2_density_does_not_create_an_executable_frontier_fallback(self):
        class N2LikeMeanField(FakeMeanField):
            def __init__(self):
                self.mol = FakeMol()
                self.mo_energy = [-1.0, -0.8, -0.4, 0.1, 0.2, 0.3]
                self.mo_occ = [2.0, 2.0, 2.0, 0.0, 0.0, 0.0]
                self.mo_coeff = np.eye(6)
                self.converged = True

        class PathologicalMP2:
            def __init__(self):
                self.t2 = np.full((3, 3, 3, 3), 0.08)

            def make_rdm1(self):
                return np.diag([2.17, 2.17, 1.36, 0.64, -0.16, -0.16])

        active_space = ActiveSpaceSpec(
            enabled=True,
            selection_method='occupation_window',
            occupation_window=(0.02, 1.98),
        )

        proposal = propose_active_space(
            N2LikeMeanField(),
            active_space,
            post_hf=PathologicalMP2(),
        )

        self.assertEqual(proposal['orbital_indices'], [])
        self.assertIsNone(proposal['ncas'])
        self.assertIsNone(proposal['nelecas'])
        self.assertIsNone(proposal['audit_summary']['estimated_nelecas'])
        self.assertTrue(proposal['audit_summary']['ncas_nelecas_consistent'])
        self.assertEqual(proposal['audit']['selected_candidate_method'], 'unresolved')
        self.assertEqual(proposal['audit']['natural_occupation_quality']['status'], 'out_of_bounds')
        self.assertEqual(proposal['audit']['t2_supplement']['status'], 'skipped_unphysical_natural_occupations')
        candidates = {item['method']: item for item in proposal['audit']['candidate_active_spaces']}
        self.assertEqual(candidates['frontier_fallback']['status'], 'diagnostic_only')

    def test_unrestricted_post_hf_density_is_combined_in_the_ao_basis(self):
        class UHFMol:
            nelectron = 2

        class UHFMeanField:
            mol = UHFMol()
            mo_coeff = np.asarray([
                np.eye(2),
                np.asarray([[0.0, 1.0], [1.0, 0.0]]),
            ])

            @staticmethod
            def get_ovlp():
                return np.eye(2)

        class UMP2Density:
            @staticmethod
            def make_rdm1():
                return np.diag([1.0, 0.0]), np.diag([1.0, 0.0])

        summary = _natural_orbital_summary(UMP2Density(), mf=UHFMeanField())

        self.assertEqual(summary['representation'], 'spin_summed_ao')
        self.assertAlmostEqual(summary['occupation_sum'], 2.0)
        self.assertEqual(
            [round(item['occupation'], 8) for item in summary['orbitals']],
            [1.0, 1.0],
        )

    def test_final_cas_natural_occupations_promote_molecular_risk(self):
        diagnostics = build_correlation_diagnostics(
            FakeMeanField(),
            FakeMol(),
            correlated_natural_occupations=[1.05, 1.01, 0.99, 0.95],
        )

        self.assertEqual(diagnostics['level'], 'strong')
        self.assertEqual(diagnostics['level_reason'], 'correlated_natural_occupations')
        self.assertIn('correlated_natural_occupations', diagnostics['warnings'])
        summary = diagnostics['correlated_natural_occupation_summary']
        self.assertEqual(summary['source'], 'cas_result.natural_occupations')

    def test_t2_supplement_rejects_remote_virtual_orbitals(self):
        class MeanFieldWithRemoteVirtual(FakeMeanField):
            def __init__(self):
                self.mol = FakeMol()
                self.mo_energy = [-1.2, -0.8, -0.4, 0.1, 0.3, 1.8]
                self.mo_occ = [2.0, 2.0, 2.0, 0.0, 0.0, 0.0]
                self.mo_coeff = np.eye(6)
                self.converged = True

        class MP2WithRemoteAmplitude:
            def __init__(self):
                self.t2 = np.zeros((3, 3, 3, 3))
                self.t2[1, 1, 2, 2] = 0.2

            def make_rdm1(self):
                return np.diag([1.99, 1.45, 2.0, 0.55, 0.01, 0.0])

        proposal = propose_active_space(
            MeanFieldWithRemoteVirtual(),
            ActiveSpaceSpec(enabled=True, selection_method='occupation_window', occupation_window=(0.02, 1.98)),
            post_hf=MP2WithRemoteAmplitude(),
        )

        self.assertEqual(proposal['orbital_indices'], [1, 3])
        excluded = proposal['audit']['t2_supplement']['excluded']
        self.assertTrue(any(item['index'] == 5 for item in excluded))
        self.assertEqual(proposal['audit']['t2_supplement']['status'], 'available')

    def test_small_block2_space_uses_screening_unless_preset_is_explicit(self):
        for options, expected in (({'nroots': 1}, 'screening'), ({'preset': 'high_accuracy'}, 'high_accuracy')):
            with self.subTest(options=options):
                proposal = propose_active_space(
                    FakeMeanField(),
                    ActiveSpaceSpec(
                        enabled=True, selection_method='occupation_window', occupation_window=(0.02, 1.98),
                        target_method='casscf', target_solver='block2_dmrg', target_solver_options=options,
                    ),
                    post_hf=FakeMP2(),
                )
                self.assertEqual(proposal['ncas'], 2)
                self.assertEqual(proposal['nelecas'], 2)
                self.assertEqual(proposal['target_solver_options']['preset'], expected)
                if 'nroots' in options:
                    self.assertEqual(proposal['target_solver_options']['nroots'], 1)
                recommended = proposal['audit']['method_recommendation']['target_solver_options']
                self.assertEqual(recommended['preset'], expected)

    def test_run_cas_method_rejects_sc_nevpt2_excited_state_root_directly(self):
        from pyscf import gto, scf  # pylint: disable=import-outside-toplevel

        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        active_space = ActiveSpaceSpec(
            enabled=True,
            selection_method='manual',
            ncas=2,
            nelecas=2,
            orbital_indices=[0, 1],
            approved=True,
        )

        with self.assertRaisesRegex(ValueError, 'supports root=0 only'):
            run_cas_method(
                mf,
                mol,
                'casscf',
                active_space,
                max_cycle=4,
                sc_nevpt2=SCNEVPT2Spec(enabled=True, root=1, density_fit=True),
            )

    def test_manual_active_space_records_inconsistent_requested_contract(self):
        active_space = ActiveSpaceSpec(
            enabled=True,
            selection_method='manual',
            ncas=4,
            nelecas=2,
            orbital_indices=[0, 1],
            approved=True,
        )

        proposal = propose_active_space(FakeMeanField(), active_space)

        self.assertEqual(proposal['orbital_indices'], [0, 1])
        self.assertFalse(proposal['audit']['ncas_nelecas_consistency']['consistent'])
        self.assertIn('ncas=4', proposal['audit']['ncas_nelecas_consistency']['messages'][0])
        self.assertEqual(proposal['audit']['manual_approval']['status'], 'approved')
        self.assertEqual(proposal['audit']['selected_candidate_method'], 'manual')
        candidates = {item['method']: item for item in proposal['audit']['candidate_active_spaces']}
        self.assertEqual(candidates['manual']['orbital_indices'], [0, 1])
        self.assertEqual(candidates['merged']['orbital_indices'], [0, 1])

    def test_chemical_baseline_is_preferred_over_a_large_threshold_union(self):
        evidence = {
            'signals': [
                {'source': 'natural_occupation', 'orbital_index': 4, 'weight': 0.20},
                {'source': 'natural_occupation', 'orbital_index': 5, 'weight': 0.20},
                {'source': 't2_amplitude', 'orbital_index': 20, 'weight': 0.12},
            ],
            'total_weight': 0.52,
        }
        candidates = [
            {
                'method': 'chemical_valence',
                'role': 'baseline',
                'status': 'available',
                'orbital_indices': list(range(12)),
                'ncas': 12,
                'estimated_nelecas': 12,
            },
            {
                'method': 'evidence_expanded',
                'role': 'expanded',
                'status': 'available',
                'orbital_indices': list(range(12)) + [20],
                'ncas': 13,
                'estimated_nelecas': 12,
            },
            {
                'method': 'merged',
                'role': 'broad',
                'status': 'available',
                'orbital_indices': list(range(34)),
                'ncas': 34,
                'estimated_nelecas': 18,
            },
        ]

        evaluated = evaluate_active_space_candidates(
            candidates,
            evidence,
            chemical_baseline_indices=list(range(12)),
            spin=0,
            target_solver='block2_dmrg',
        )
        recommended, decision = recommend_active_space_candidate(
            evaluated,
            selection_method='occupation_window',
            recovery_candidate_method=None,
        )

        self.assertEqual(decision['selected_candidate_method'], 'chemical_valence')
        self.assertTrue(next(item for item in recommended if item['method'] == 'chemical_valence')['recommended'])
        self.assertFalse(next(item for item in recommended if item['method'] == 'merged')['recommended'])

    def test_automatic_selection_does_not_truncate_to_a_stale_requested_ncas(self):
        proposal = propose_active_space(
            FakeMeanField(),
            ActiveSpaceSpec(
                enabled=True,
                selection_method='occupation_window',
                occupation_window=(0.02, 1.98),
                ncas=1,
            ),
            post_hf=FakeMP2(),
        )

        self.assertEqual(proposal['orbital_indices'], [1, 2])
        self.assertEqual(proposal['ncas'], 2)
        self.assertEqual(proposal['audit']['selection_parameters']['requested_ncas'], 1)
        reasons = [
            reason
            for orbital in proposal['audit']['orbitals']
            for reason in orbital.get('selection_reasons') or []
        ]
        self.assertFalse(any('truncated_by_requested_ncas' in reason for reason in reasons))

    def test_critical_missing_evidence_is_retained_as_the_next_larger_candidate(self):
        evidence = {
            'signals': [
                {'source': 'natural_occupation', 'orbital_index': 4, 'weight': 0.20},
                {'source': 'natural_occupation', 'orbital_index': 14, 'weight': 0.40},
            ],
            'total_weight': 0.60,
        }
        candidates = [
            {
                'method': 'chemical_valence',
                'role': 'baseline',
                'status': 'available',
                'orbital_indices': list(range(12)),
                'ncas': 12,
                'estimated_nelecas': 12,
            },
            {
                'method': 'evidence_expanded',
                'role': 'expanded',
                'status': 'available',
                'orbital_indices': list(range(21)),
                'ncas': 21,
                'estimated_nelecas': 12,
            },
            {
                'method': 'merged',
                'role': 'broad',
                'status': 'available',
                'orbital_indices': list(range(20)),
                'ncas': 20,
                'estimated_nelecas': 14,
            },
        ]

        evaluated = evaluate_active_space_candidates(
            candidates,
            evidence,
            chemical_baseline_indices=list(range(12)),
            spin=0,
            target_solver='block2_dmrg',
        )
        recommended, decision = recommend_active_space_candidate(
            evaluated,
            selection_method='occupation_window',
            recovery_candidate_method=None,
        )

        self.assertEqual(decision['selection_policy'], 'smallest_chemically_complete_first')
        self.assertEqual(decision['selected_candidate_method'], 'chemical_valence')
        self.assertEqual(decision['expansion_candidate_method'], 'evidence_expanded')
        self.assertEqual(decision['critical_missing_orbital_indices'], [14])
        selected = next(item for item in recommended if item['recommended'])
        self.assertEqual(selected['orbital_indices'], list(range(12)))
        expanded = next(item for item in recommended if item['method'] == 'evidence_expanded')
        self.assertEqual(expanded['recommendation_stage'], 'next_expansion')
        self.assertEqual(expanded['orbital_indices'], list(range(21)))
        reviewable_sizes = [
            item['ncas']
            for item in recommended
            if item.get('status') in ('available', 'mapping_ambiguous')
        ]
        self.assertEqual(reviewable_sizes, sorted(reviewable_sizes))

    def test_smallest_complete_policy_is_independent_of_candidate_scale(self):
        for baseline_ncas, expanded_ncas, broad_ncas in ((4, 6, 9), (8, 11, 16)):
            with self.subTest(
                baseline_ncas=baseline_ncas,
                expanded_ncas=expanded_ncas,
                broad_ncas=broad_ncas,
            ):
                evidence = {
                    'signals': [
                        {
                            'source': 'natural_occupation',
                            'orbital_index': baseline_ncas,
                            'weight': 0.40,
                        },
                    ],
                    'total_weight': 0.40,
                }
                candidates = [
                    {
                        'method': 'merged',
                        'role': 'broad',
                        'status': 'available',
                        'orbital_indices': list(range(broad_ncas)),
                        'ncas': broad_ncas,
                        'estimated_nelecas': baseline_ncas,
                    },
                    {
                        'method': 'evidence_expanded',
                        'role': 'expanded',
                        'status': 'available',
                        'orbital_indices': list(range(expanded_ncas)),
                        'ncas': expanded_ncas,
                        'estimated_nelecas': baseline_ncas,
                    },
                    {
                        'method': 'chemical_valence',
                        'role': 'baseline',
                        'status': 'available',
                        'orbital_indices': list(range(baseline_ncas)),
                        'ncas': baseline_ncas,
                        'estimated_nelecas': baseline_ncas,
                    },
                ]

                evaluated = evaluate_active_space_candidates(
                    candidates,
                    evidence,
                    chemical_baseline_indices=list(range(baseline_ncas)),
                    spin=0,
                    target_solver='block2_dmrg',
                )
                recommended, decision = recommend_active_space_candidate(
                    evaluated,
                    selection_method='occupation_window',
                    recovery_candidate_method=None,
                )

                self.assertEqual(decision['selected_candidate_method'], 'chemical_valence')
                self.assertEqual(decision['expansion_candidate_method'], 'evidence_expanded')
                self.assertEqual(
                    [item['ncas'] for item in recommended],
                    [baseline_ncas, expanded_ncas, broad_ncas],
                )

    def test_molecular_correlation_risk_splits_physics_and_solver_stress(self):
        scf_stability = {
            'status': 'completed',
            'stable': False,
            'internal_stable': False,
            'external_stable': True,
        }

        diagnostics = build_correlation_diagnostics(
            FakeMeanField(),
            FakeMol(),
            post_hf=FakeMP2(),
            scf_stability=scf_stability,
            reference_energy=-1.0,
            correlation_energy=-0.2,
        )

        self.assertEqual(diagnostics['kind'], 'molecular_correlation_diagnostics')
        risk = diagnostics['molecular_correlation_risk']
        self.assertEqual(risk['kind'], 'molecular_correlation_risk')
        self.assertIn('physics_score', risk)
        self.assertIn('physics_level', risk)
        self.assertIn('solver_stress_score', risk)
        self.assertIn('solver_stress_level', risk)
        self.assertGreaterEqual(risk['physics_score'], 0.0)
        self.assertGreater(risk['solver_stress_score'], 0.0)
        self.assertEqual(diagnostics['scf_stability']['stable'], False)
        self.assertIn('method_recommendation', risk)

    def test_molecular_nonconvergence_promotes_solver_stress_without_overwriting_physics(self):
        mean_field = FakeMeanField()
        mean_field.converged = False

        diagnostics = build_correlation_diagnostics(mean_field, FakeMol())
        risk = diagnostics['molecular_correlation_risk']

        self.assertEqual(risk['level'], 'strong')
        self.assertEqual(risk['level_reason'], 'solver_nonconvergence')
        self.assertEqual(risk['solver_stress_level'], 'strong')
        self.assertEqual(diagnostics['physics_level'], risk['physics_level'])
        self.assertEqual(diagnostics['solver_stress_level'], 'strong')

    def test_normal_somos_do_not_force_open_shell_multireference_routing(self):
        for spin in (1, 2, -1):
            for unrestricted in (False, True):
                with self.subTest(spin=spin, unrestricted=unrestricted):
                    mf = FakeMeanField()
                    mf.mol.spin = spin
                    mf.mol.nelectron = 2 + abs(spin)
                    occupations = np.array([2.] + [1.] * abs(spin) + [0.])
                    mf.mo_coeff = np.eye(len(occupations))
                    mf.mo_occ = occupations
                    mf.mo_energy = np.linspace(-1., 1., len(occupations))
                    mf.spin_square = lambda: (abs(spin) / 2.) * (abs(spin) / 2. + 1.)
                    if unrestricted:
                        alpha = (occupations > 0).astype(float)
                        beta = (occupations > 1).astype(float)
                        if spin < 0:
                            alpha, beta = beta, alpha
                        mf.mo_occ = np.array([alpha, beta])
                        mf.mo_coeff = np.array([mf.mo_coeff, mf.mo_coeff])
                        mf.mo_energy = np.array([mf.mo_energy, mf.mo_energy])
                        mf.get_ovlp = lambda: np.eye(len(occupations))
                        mf.make_rdm1 = lambda: np.array([np.diag(alpha), np.diag(beta)])
                    correlated = occupations.copy()
                    correlated[0] -= .01
                    correlated[-1] += .01
                    diagnostics = build_correlation_diagnostics(
                        mf, mf.mol, correlated_natural_occupations=correlated.tolist(), current_method='mp2',
                    )
                    risk = diagnostics['molecular_correlation_risk']
                    components = {item['name']: item for item in risk['physics_components']}
                    self.assertIsNone(components['open_shell']['score'])
                    self.assertAlmostEqual(components['mean_field_fractional_occupations']['score'], 0.)
                    metrics = risk['correlated_natural_occupation_metrics']
                    self.assertAlmostEqual(metrics['max_fractionality'], 1.)
                    self.assertAlmostEqual(metrics['routing']['score'], .01)
                    self.assertEqual(metrics['routing']['reference_occupations'], occupations.tolist())
                    self.assertNotEqual(risk['routing_level'], 'strong')
                    self.assertNotIn('casscf', diagnostics['method_recommendation']['preferred'])
                    self.assertNotIn('correlated_natural_occupations', diagnostics['warnings'])
                    self.assertNotIn('fractional_orbital_occupations', diagnostics['warnings'])
                    # The raw SOMOs remain available to active-space selection.
                    self.assertEqual(len(diagnostics['fractional_occupations']), abs(spin))

    def test_real_open_shell_densities_and_stretched_singlet_keep_distinct_routes(self):
        from pyscf import fci, gto, mp, scf

        cases = [
            ('CH3', 'C 0 0 0; H 1.079 0 0; H -.5395 .93444 0; H -.5395 -.93444 0', 1),
            ('triplet O2', 'O 0 0 0; O 0 0 1.21', 2),
        ]
        for label, atom, spin in cases:
            with self.subTest(molecule=label):
                mol = gto.M(atom=atom, basis='sto-3g', spin=spin, verbose=0)
                mf = scf.UHF(mol).run(conv_tol=1.e-10)
                self.assertTrue(mf.converged)
                post_hf = mp.UMP2(mf).run()
                diagnostics = build_correlation_diagnostics(mf, mol, post_hf=post_hf, current_method='mp2')
                metrics = diagnostics['molecular_correlation_risk']['correlated_natural_occupation_metrics']
                self.assertEqual(metrics['status'], 'available')
                self.assertGreater(metrics['max_fractionality'], .95)
                self.assertLess(metrics['routing']['score'], .1)
                self.assertNotEqual(diagnostics['routing_level'], 'strong')
                self.assertNotIn('casscf', diagnostics['method_recommendation']['preferred'])

        mol = gto.M(atom='H 0 0 0; H 0 0 3', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        solver = fci.FCI(mf).run()
        occupations = np.linalg.eigvalsh(solver.make_rdm1(solver.ci, mol.nao_nr(), mol.nelec)).tolist()
        diagnostics = build_correlation_diagnostics(mf, mol, correlated_natural_occupations=occupations)
        self.assertEqual(diagnostics['physics_level'], 'strong')
        self.assertEqual(diagnostics['routing_level'], 'strong')

    def test_open_shell_additional_fractionality_still_promotes_multireference(self):
        for spin in (1, 2):
            with self.subTest(spin=spin):
                mf = FakeMeanField()
                mf.mol.spin = spin
                occupations = [1.] * (abs(spin) + 2)
                for spectrum in (occupations, [2.] + occupations + [0.]):
                    risk = build_molecular_correlation_risk(
                        mf, mf.mol, correlated_natural_occupations=spectrum, spin_square=spin / 2. * (spin / 2. + 1.),
                    )
                    self.assertEqual(risk['physics_level'], 'strong')
                    self.assertEqual(risk['routing_level'], 'strong')
                    self.assertEqual(risk['level_reason'], 'correlated_natural_occupations')

    def test_missing_uno_is_unavailable_evidence_for_broken_symmetry(self):
        mf = FakeMeanField()
        mf.mol.spin = 0
        mf.mo_occ = np.array([[1., 0.], [1., 0.]])
        mf.mo_energy = np.array([[-1., 1.], [-1., 1.]])
        mf.mo_coeff = np.array([np.eye(2), np.eye(2)])
        mf.spin_square = lambda: 1.
        mf.make_rdm1 = lambda: np.array([np.diag([1., 0.]), np.diag([0., 1.])])
        mf.get_ovlp = lambda: np.zeros((2, 2))

        for risk in (
            build_molecular_correlation_risk(mf, mf.mol, fractional_occupations=None),
            build_correlation_diagnostics(mf, mf.mol)['molecular_correlation_risk'],
        ):
            component = next(item for item in risk['physics_components'] if item['name'] == 'mean_field_fractional_occupations')
            self.assertEqual(component['status'], 'unavailable')
            self.assertIsNone(component['score'])
            self.assertNotEqual(risk['level_reason'], 'uhf_broken_symmetry_uno')
            self.assertTrue(risk['reference_spin_symmetry']['broken_symmetry'])

    def test_mp2_recommends_ccsd_for_moderate_fractionality_or_nonphysical_density(self):
        for spectrum, physics, level, reason in (
            ([1.4, 1.4, 0.6, 0.6], 'moderate', 'moderate', 'correlated_natural_occupations_moderate'),
            ([3.1, 1.0, 0.0], 'weak', 'strong', 'nonphysical_correlated_density'),
        ):
            with self.subTest(reason=reason):
                diagnostics = build_correlation_diagnostics(
                    FakeMeanField(), FakeMol(), correlated_natural_occupations=spectrum, current_method='mp2',
                )
                risk = diagnostics['molecular_correlation_risk']
                self.assertEqual(risk['physics_level'], physics)
                self.assertEqual(risk['level'], level)
                self.assertEqual(risk['level_reason'], reason)
                self.assertEqual(risk['routing_level'], 'moderate')
                self.assertEqual(risk['method_recommendation']['preferred'][0], 'ccsd')
                if reason == 'nonphysical_correlated_density':
                    self.assertEqual(risk['solver_stress_level'], 'strong')
                    self.assertIn(reason, diagnostics['warnings'])
                    self.assertEqual(diagnostics['method_recommendation']['preferred'], ['ccsd'])
                    self.assertNotIn('review_active_space', diagnostics['recommended_next_steps'])
                    self.assertIn('run_ccsd_diagnostics', diagnostics['recommended_next_steps'])

    def test_unstable_scf_has_at_least_moderate_solver_stress(self):
        diagnostics = build_correlation_diagnostics(
            FakeMeanField(),
            FakeMol(),
            scf_stability={
                'status': 'completed',
                'stable': False,
                'internal_stable': False,
                'external_stable': False,
            },
        )

        self.assertEqual(diagnostics['solver_stress_level'], 'moderate')
        self.assertIn('scf_instability', diagnostics['warnings'])

    def test_completed_casscf_diagnostics_do_not_request_active_space_approval_again(self):
        diagnostics = build_correlation_diagnostics(
            FakeMeanField(),
            FakeMol(),
            correlated_natural_occupations=[1.8, 1.0, 1.0, 0.2],
            current_method='casscf',
        )

        self.assertNotIn('review_active_space', diagnostics['recommended_next_steps'])
        self.assertNotIn('consider_casci_or_casscf', diagnostics['recommended_next_steps'])
        self.assertIn('validate_active_space_completeness', diagnostics['recommended_next_steps'])
        self.assertIn('consider_post_cas_dynamic_correlation', diagnostics['recommended_next_steps'])
        self.assertEqual(diagnostics['method_recommendation']['preferred'], ['casscf'])
        self.assertIn(
            'current multireference treatment completed',
            diagnostics['method_recommendation']['next_step'],
        )

    def test_ccsd_t1_d1_promotes_multireference_routing(self):
        diagnostics = build_correlation_diagnostics(
            FakeMeanField(),
            FakeMol(),
            post_hf=FakeCCSD(amplitude=0.12),
            reference_energy=-1.0,
            correlation_energy=-0.2,
        )

        t1_d1 = diagnostics['ccsd_t1_d1']
        self.assertEqual(t1_d1['status'], 'available')
        self.assertAlmostEqual(t1_d1['t1'], 0.06)
        self.assertAlmostEqual(t1_d1['d1'], 0.12)
        self.assertTrue(t1_d1['promote_to_multireference'])
        self.assertEqual(diagnostics['level'], 'strong')
        self.assertEqual(
            diagnostics['molecular_correlation_risk']['level_reason'],
            'ccsd_t1_d1_promotion',
        )
        self.assertIn('ccsd_t1_d1', {
            item['name'] for item in diagnostics['molecular_correlation_risk']['solver_stress_components']
        })
        self.assertIn('casscf', diagnostics['method_recommendation']['preferred'])
        self.assertIn('ccsd_t1_d1_multireference_promotion', diagnostics['warnings'])

    def test_frontier_orbital_degeneracy_flags_closed_shell_clusters(self):
        class DegenerateMeanField(FakeMeanField):
            def __init__(self):
                super().__init__()
                self.mo_energy = [-1.0, -0.210, -0.205, 0.100, 0.108, 0.9]
                self.mo_occ = [2.0, 2.0, 2.0, 0.0, 0.0, 0.0]
                self.mo_coeff = np.eye(6)

        diagnostics = build_correlation_diagnostics(DegenerateMeanField(), FakeMol())

        frontier = diagnostics['frontier_orbital_degeneracy']
        self.assertEqual(frontier['status'], 'available')
        self.assertEqual(frontier['max_same_spin_degeneracy'], 2)
        self.assertGreaterEqual(frontier['score'], 0.5)
        self.assertIn('frontier_orbital_degeneracy', diagnostics['warnings'])
        component_names = {
            item['name']
            for item in diagnostics['molecular_correlation_risk']['physics_components']
        }
        self.assertIn('frontier_orbital_degeneracy', component_names)

    def test_frontier_orbital_degeneracy_checks_alpha_beta_pairs(self):
        from pyscf_agent.backend.artifacts import compact_structured_results
        from pyscf_agent.backend.script_helpers import _collect_result_payload

        class OpenShellMol(FakeMol):
            spin = 1

        class OpenShellMeanField(FakeMeanField):
            def __init__(self):
                super().__init__()
                self.mol = OpenShellMol()
                self.mo_energy = np.array([
                    [-1.0, -0.300, 0.100],
                    [-1.0, -0.305, 0.120],
                ])
                self.mo_occ = np.array([
                    [1.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                ])
                self.mo_coeff = np.array([np.eye(3), np.eye(3)])

            def spin_square(self):
                return 0.75

        mf = OpenShellMeanField()
        diagnostics = build_correlation_diagnostics(mf, mf.mol)

        frontier = diagnostics['frontier_orbital_degeneracy']
        degenerate_pairs = {
            item['pair']
            for item in frontier['alpha_beta']['degenerate_pairs']
        }
        self.assertIn('alpha_homo-beta_lumo', degenerate_pairs)
        self.assertIn('alpha_beta_frontier_degeneracy', diagnostics['warnings'])
        self.assertEqual(frontier['selected_channel'], 'alpha')

        # Only beta has a small gap, even when alpha has no virtual orbital.
        mf.mo_energy[1, 0] = -0.315
        for last_alpha in (0., 1.):
            with self.subTest(last_alpha=last_alpha):
                mf.mo_occ[0, -1] = last_alpha
                diagnostics = build_correlation_diagnostics(mf, mf.mol)
                self.assertIn('small_homo_lumo_gap', diagnostics['warnings'])
                result = compact_structured_results(_collect_result_payload(mf, mf.mol, -1., ['homo_lumo'], ''))
                orbitals = result['frontier_orbitals']
                self.assertEqual(orbitals['selected_channel'], 'beta')
                self.assertEqual(orbitals['spin_channels']['alpha']['lumo'], None if last_alpha else 0.1)
                for key in ('homo', 'lumo', 'gap'):
                    self.assertEqual(result[key], diagnostics[key])
                    self.assertEqual(result[key], orbitals['spin_channels']['beta'][key])
                self.assertAlmostEqual(result['gap'], 0.01)

    def test_closed_shell_uhf_does_not_treat_spin_pair_as_fractional_or_degenerate(self):
        class ClosedShellMeanField(FakeMeanField):
            def __init__(self):
                super().__init__()
                self.mo_energy = np.array([
                    [-0.8, 0.3],
                    [-0.8, 0.3],
                ])
                self.mo_occ = np.array([
                    [1.0, 0.0],
                    [1.0, 0.0],
                ])
                self.mo_coeff = np.array([np.eye(2), np.eye(2)])

        diagnostics = build_correlation_diagnostics(ClosedShellMeanField(), FakeMol())

        frontier = diagnostics['frontier_orbital_degeneracy']
        self.assertFalse(frontier['alpha_beta']['evaluated'])
        self.assertFalse(frontier['alpha_beta']['degenerate_pairs'])
        self.assertNotIn('alpha_beta_frontier_degeneracy', diagnostics['warnings'])
        self.assertNotIn('fractional_orbital_occupations', diagnostics['warnings'])
        self.assertFalse(diagnostics['fractional_occupations'])

    def test_broken_symmetry_singlet_uhf_keeps_dissociation_warning_and_uno_occupations(self):
        class SingletMol(FakeMol):
            spin = 0
            nelectron = 2

        class BrokenSymmetryMeanField(FakeMeanField):
            def __init__(self):
                super().__init__()
                self.mol = SingletMol()
                self.mo_energy = np.array([
                    [-0.4, 0.2],
                    [-0.4, 0.2],
                ])
                self.mo_occ = np.array([
                    [1.0, 0.0],
                    [1.0, 0.0],
                ])
                self.mo_coeff = np.array([np.eye(2), np.eye(2)])

            def get_ovlp(self):
                return np.eye(2)

            def make_rdm1(self):
                return np.array([
                    [[1.0, 0.0], [0.0, 0.0]],
                    [[0.0, 0.0], [0.0, 1.0]],
                ])

            def spin_square(self):
                return 1.0

        diagnostics = build_correlation_diagnostics(BrokenSymmetryMeanField(), SingletMol())

        frontier = diagnostics['frontier_orbital_degeneracy']
        self.assertTrue(frontier['alpha_beta']['evaluated'])
        self.assertTrue(frontier['alpha_beta']['degenerate_pairs'])
        self.assertEqual(
            diagnostics['mean_field_occupation_summary']['source'],
            'uhf_spin_summed_ao_density_uno',
        )
        self.assertEqual([item['occupation'] for item in diagnostics['fractional_occupations']], [1.0, 1.0])
        self.assertIn('unrestricted_spin_symmetry_breaking', diagnostics['warnings'])
        self.assertIn('alpha_beta_frontier_degeneracy', diagnostics['warnings'])
        self.assertEqual(diagnostics['molecular_correlation_risk']['level'], 'strong')

    def test_scf_stability_summary_parses_return_status(self):
        class StableMeanField(FakeMeanField):
            def stability(self, **kwargs):
                self.stability_kwargs = kwargs
                return 'internal_orbitals', 'external_orbitals', True, False

        mean_field = StableMeanField()
        summary = build_scf_stability_summary(mean_field)

        self.assertEqual(summary['status'], 'completed')
        self.assertFalse(summary['stable'])
        self.assertTrue(summary['internal_stable'])
        self.assertFalse(summary['external_stable'])
        self.assertTrue(summary['orbital_update_available'])
        self.assertEqual(mean_field.stability_kwargs['nroots'], 1)

    def test_avas_projection_produces_a_reusable_cas_initial_guess(self):
        from pyscf import gto, scf  # pylint: disable=import-outside-toplevel

        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        proposal = propose_active_space(
            mf,
            ActiveSpaceSpec(
                enabled=True,
                selection_method='avas',
                avas_targets=['atom:0,1'],
            ),
            mol=mol,
        )

        self.assertEqual(proposal['selection_method'], 'avas')
        self.assertEqual(proposal['ncas'], 2)
        self.assertEqual(proposal['nelecas'], 2)
        self.assertTrue(proposal['initial_mo_coeff'])
        avas_candidate = {
            item['method']: item
            for item in proposal['audit']['candidate_active_spaces']
        }['avas']
        self.assertEqual(avas_candidate['status'], 'available')
        self.assertEqual(avas_candidate['resolved_targets'], ['0 H 1s', '1 H 1s'])

        result = run_cas_method(
            mf,
            mol,
            'casscf',
            ActiveSpaceSpec(
                enabled=True,
                selection_method='avas',
                ncas=proposal['ncas'],
                nelecas=proposal['nelecas'],
                orbital_indices=proposal['orbital_indices'],
                initial_mo_coeff=proposal['initial_mo_coeff'],
                avas_targets=['atom:0,1'],
                approved=True,
            ),
            max_cycle=40,
        )
        self.assertTrue(result['converged'])
        self.assertEqual(result['initial_orbital_guess'], 'active_space.initial_mo_coeff')

    def test_molecular_low_energy_roots_flag_numerical_degeneracy(self):
        diagnostics = build_correlation_diagnostics(
            FakeMeanField(),
            FakeMeanField().mol,
            state_energies=[-1.0, -1.0 + 1.0e-10, -0.8],
            state_sector={
                'electron_count': 4,
                'spin_2s': 0,
                'scope': 'fixed_particle_spin_projection_sector',
            },
        )

        manifold = diagnostics['low_energy_manifold']
        self.assertEqual(manifold['classification'], 'numerically_degenerate')
        self.assertEqual(manifold['ground_state_count_within_numerical_tolerance'], 2)
        self.assertIn('many_body_ground_state_degeneracy', diagnostics['warnings'])
        self.assertEqual(diagnostics['molecular_correlation_risk']['level'], 'strong')

    def test_pyscf_cas_methods_support_multiple_targeted_roots(self):
        from pyscf import gto, scf  # pylint: disable=import-outside-toplevel

        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        active_space = ActiveSpaceSpec(
            enabled=True,
            selection_method='manual',
            ncas=2,
            nelecas=2,
            orbital_indices=[0, 1],
            approved=True,
        )

        casci = run_cas_method(
            mf,
            mol,
            'casci',
            active_space,
            max_cycle=30,
            solver_options={'nroots': 2},
        )
        casscf = run_cas_method(
            mf,
            mol,
            'casscf',
            active_space,
            max_cycle=30,
            solver_options={'nroots': 2, 'state_average_weights': [0.5, 0.5]},
        )

        self.assertEqual(len(casci['state_energies']), 2)
        self.assertEqual(casci['orbital_optimization_mode'], 'state_specific')
        self.assertEqual(len(casscf['state_energies']), 2)
        self.assertEqual(casscf['orbital_optimization_mode'], 'state_averaged')
        self.assertEqual(casscf['state_average_weights'], [0.5, 0.5])
        self.assertEqual(len(casscf['natural_occupations']), 2)

        single_root_casscf = run_cas_method(
            mf,
            mol,
            'casscf',
            active_space,
            max_cycle=30,
            solver_options={'nroots': 1, 'state_average_weights': [1.0]},
        )
        self.assertEqual(single_root_casscf['orbital_optimization_mode'], 'state_specific')
        self.assertNotIn('state_average_energy', single_root_casscf)
        self.assertNotIn('state_average_weights', single_root_casscf)


@unittest.skipIf(np is None, 'numpy is required for probe stability tests')
class ProbeScfInstabilityTests(unittest.TestCase):
    """A UHF probe must leave the spin-restricted saddle point of a stretched bond."""

    def _n2_uhf(self, bond_length):
        from pyscf import gto, scf  # pylint: disable=import-outside-toplevel

        mol = gto.M(atom=f'N 0 0 0; N 0 0 {bond_length}', basis='sto-3g', verbose=0)
        mf = scf.UHF(mol)
        self.addCleanup(close_temporary_scf_checkpoint, mf)
        mf.conv_tol = 1e-10
        mf.kernel()
        return mol, mf

    def _h2o_uhf(self, bond_factor, max_cycle=50):
        import numpy  # pylint: disable=import-outside-toplevel
        from pyscf import gto, scf  # pylint: disable=import-outside-toplevel

        r, angle = bond_factor * 0.9572, numpy.radians(104.52)
        y, z = r * numpy.sin(angle / 2), r * numpy.cos(angle / 2)
        mol = gto.M(atom=f'O 0 0 0; H 0 {y} {z}; H 0 {-y} {z}', basis='cc-pvdz', verbose=0)
        mf = scf.UHF(mol)
        self.addCleanup(close_temporary_scf_checkpoint, mf)
        mf.conv_tol = 1e-9
        mf.max_cycle = max_cycle
        mf.kernel()
        return mf

    def test_spin_restricted_uhf_triplet_instability_is_found(self):
        # Stretched H2O (1.5 x 0.9572 A): PySCF's single symmetric Davidson guess
        # reports the spin-restricted UHF solution as internally stable although
        # a lower broken-symmetry solution exists (found at 1.4 and 1.6 by noise).
        from pyscf_agent.backend.correlation.molecular import (
            follow_internal_scf_instability,
            uhf_internal_stability,
        )

        mf = self._h2o_uhf(1.5)
        self.assertAlmostEqual(mf.spin_square()[0], 0.0, places=6)
        self.assertTrue(mf.stability(internal=True, external=False, return_status=True)[2])
        self.assertFalse(uhf_internal_stability(mf)[1])
        restricted_like_energy = mf.e_tot
        energy = follow_internal_scf_instability(mf)
        self.assertLess(energy, restricted_like_energy - 0.01)
        self.assertGreater(mf.spin_square()[0], 0.5)

    def test_failed_probe_scf_is_recovered_with_second_order_steps(self):
        # Stretched H2O (2.2 x 0.9572 A): DIIS oscillates and does not converge.
        from pyscf_agent.backend.correlation.molecular import (
            follow_internal_scf_instability,
            recover_scf_with_second_order,
        )

        mf = self._h2o_uhf(2.2)
        self.assertFalse(mf.converged)
        recovered = recover_scf_with_second_order(mf)
        self.assertTrue(recovered.converged)
        follow_internal_scf_instability(recovered)
        following = build_scf_stability_summary(recovered)['instability_following']
        self.assertEqual(following['scf_convergence_recovery']['method'], 'second_order_newton')
        self.assertTrue(following['scf_convergence_recovery']['converged'])
        self.assertEqual(following['status'], 'followed')
        self.assertGreater(recovered.spin_square()[0], 1.0)

    def test_broken_symmetry_uno_is_not_hidden_by_a_nonphysical_correlated_density(self):
        from pyscf_agent.backend.correlation.molecular import (
            follow_internal_scf_instability,
            uhf_internal_stability,
        )

        mol, mf = self._n2_uhf(2.41494)
        restricted_like_energy = mf.e_tot
        self.assertAlmostEqual(mf.spin_square()[0], 0.0, places=6)

        rotated, stable = uhf_internal_stability(mf)
        self.assertFalse(stable)
        density_before = mf.make_rdm1()
        np.testing.assert_allclose(density_before[0], density_before[1], atol=1e-7)
        rotated_density = mf.make_rdm1(rotated, mf.mo_occ)
        self.assertGreater(np.linalg.norm(rotated_density[0] - rotated_density[1]), 0.1)

        energy = follow_internal_scf_instability(mf)

        self.assertLess(energy, restricted_like_energy - 0.5)
        self.assertGreater(mf.spin_square()[0], 2.0)
        summary = build_scf_stability_summary(mf)
        following = summary['instability_following']
        self.assertEqual(following['status'], 'followed')
        self.assertTrue(all(step['accepted'] for step in following['steps']))
        self.assertAlmostEqual(following['energy_lowering'], energy - restricted_like_energy)
        self.assertIs(summary['internal_stable'], True)

        risk = build_correlation_diagnostics(
            mf,
            mol,
            correlated_natural_occupations=[3.1, 1.0, 0.0],
            current_method='mp2',
        )['molecular_correlation_risk']

        self.assertEqual(risk['physics_level'], 'strong')
        self.assertEqual(risk['level'], 'strong')
        self.assertEqual(risk['routing_level'], 'strong')
        self.assertIn('casscf', risk['method_recommendation']['preferred'])

    def test_failed_instability_newton_recovery_preserves_reference_and_frontier_gap(self):
        from pyscf.scf import chkfile
        from pyscf_agent.backend.correlation.molecular import follow_internal_scf_instability
        from pyscf_agent.backend.script_helpers import _extract_homo_lumo

        _mol, mf = self._n2_uhf(2.41494)
        energy_before = mf.e_tot
        mo_energy_before = mf.mo_energy.copy()
        mo_coeff_before = mf.mo_coeff.copy()
        mo_occ_before = mf.mo_occ.copy()
        fock_before = mf.get_fock(dm=mf.make_rdm1())
        summary_before = mf.scf_summary.copy()
        cycles_before = mf.cycles
        _, checkpoint_before = chkfile.load_scf(mf.chkfile)
        homo_before, lumo_before = _extract_homo_lumo(mf.mo_energy, mf.mo_occ)
        mf.max_cycle = 1

        self.assertEqual(follow_internal_scf_instability(mf), energy_before)

        step, = build_scf_stability_summary(mf)['instability_following']['steps']
        self.assertFalse(step['accepted'])
        self.assertEqual(step['rejection_reason'], 'not_converged')
        self.assertEqual(step['second_order_recovery']['method'], 'second_order_newton')
        self.assertLess(step['second_order_recovery']['initial_energy'], energy_before)
        self.assertFalse(step['second_order_recovery']['converged'])
        self.assertTrue(mf.converged)
        self.assertEqual(mf.cycles, cycles_before)
        self.assertEqual(mf.scf_summary, summary_before)
        np.testing.assert_array_equal(mf.mo_energy, mo_energy_before)
        np.testing.assert_array_equal(mf.mo_coeff, mo_coeff_before)
        np.testing.assert_array_equal(mf.mo_occ, mo_occ_before)
        fock = mf.get_fock(dm=mf.make_rdm1())
        # Preserve the Fock matrix, including the reference's SCF residual.
        np.testing.assert_allclose(fock, fock_before, atol=1e-10, rtol=0)
        fock_energy, _ = mf.eig(fock, mf.get_ovlp())
        np.testing.assert_allclose(mf.mo_energy, fock_energy, atol=1e-7, rtol=0)
        homo_after, lumo_after = _extract_homo_lumo(mf.mo_energy, mf.mo_occ)
        self.assertEqual(lumo_before - homo_before, lumo_after - homo_after)
        _, checkpoint_after = chkfile.load_scf(mf.chkfile)
        for key in checkpoint_before:
            np.testing.assert_array_equal(checkpoint_after[key], checkpoint_before[key])

    def test_lower_energy_instability_step_is_accepted_after_newton_recovery(self):
        from pyscf.scf import chkfile
        from pyscf_agent.backend.correlation.molecular import follow_internal_scf_instability

        _mol, mf = self._n2_uhf(2.41494)
        energy_before = mf.e_tot
        tolerances = (mf.conv_tol, mf.conv_tol_grad)
        mf.max_cycle = 4

        energy_after = follow_internal_scf_instability(mf)

        following = build_scf_stability_summary(mf)['instability_following']
        step, = following['steps']
        recovery = step['second_order_recovery']
        self.assertEqual(following['status'], 'followed')
        self.assertTrue(step['accepted'])
        self.assertNotIn('rejection_reason', step)
        self.assertEqual(recovery['method'], 'second_order_newton')
        self.assertFalse(recovery['initial_converged'])
        self.assertTrue(recovery['converged'])
        self.assertLess(energy_after, energy_before - 0.5)
        self.assertEqual(energy_after, recovery['final_energy'])
        self.assertAlmostEqual(energy_after, sum(mf.scf_summary.values()), places=10)
        self.assertEqual((mf.conv_tol, mf.conv_tol_grad), tolerances)
        _, checkpoint = chkfile.load_scf(mf.chkfile)
        self.assertEqual(checkpoint['e_tot'], energy_after)
        np.testing.assert_array_equal(checkpoint['mo_energy'], mf.mo_energy)

    def test_converged_instability_step_without_lower_energy_is_rejected(self):
        from unittest.mock import patch
        from pyscf_agent.backend.correlation import molecular

        _mol, mf = self._n2_uhf(1.0977)
        energy_before = mf.e_tot
        with patch.object(molecular, 'uhf_internal_stability', return_value=(mf.mo_coeff, False)):
            self.assertEqual(molecular.follow_internal_scf_instability(mf), energy_before)

        step, = build_scf_stability_summary(mf)['instability_following']['steps']
        self.assertTrue(step['converged'])
        self.assertFalse(step['accepted'])
        self.assertEqual(step['rejection_reason'], 'not_lowering')
        self.assertIsNone(step['second_order_recovery'])

    def test_equilibrium_n2_probe_keeps_the_stable_closed_shell_solution(self):
        from pyscf_agent.backend.correlation.molecular import follow_internal_scf_instability

        _mol, mf = self._n2_uhf(1.0977)
        energy_before = mf.e_tot

        energy = follow_internal_scf_instability(mf)

        self.assertEqual(energy, energy_before)
        self.assertEqual(build_scf_stability_summary(mf)['instability_following']['status'], 'stable')
        self.assertAlmostEqual(mf.spin_square()[0], 0.0, places=6)

    def test_chemical_valence_compaction_keeps_degenerate_pi_unos_of_broken_symmetry_uhf(self):
        from pyscf import mcscf, scf  # pylint: disable=import-outside-toplevel
        from pyscf_agent.backend.correlation.active_space import (
            _canonical_orbital_table,
            _chemical_valence_candidate,
            _spin_adapted_projection_reference,
        )
        from pyscf_agent.backend.correlation.molecular import follow_internal_scf_instability

        mol, mf = self._n2_uhf(1.53678)
        follow_internal_scf_instability(mf)
        projection_mf, projection_reference = _spin_adapted_projection_reference(mf, mol)
        table_by_index = {int(row['index']): row for row in _canonical_orbital_table(mf)}

        candidate = _chemical_valence_candidate(
            mf,
            mol,
            ActiveSpaceSpec(enabled=True),
            table_by_index,
            projection_mf=projection_mf,
            projection_reference=projection_reference,
        )

        coefficient = np.asarray(candidate['initial_mo_coeff'])
        start = candidate['avas_parameters']['active_column_start']
        ncas = candidate['ncas']
        overlap = mol.intor('int1e_ovlp')
        captured = ((projection_mf.mo_coeff.T @ overlap @ coefficient[:, start:start + ncas]) ** 2).sum(axis=1)
        selected = sorted(int(index) for index in np.argsort(-captured)[:ncas])
        occupations = np.asarray(projection_reference['natural_occupations'])
        # The nearly doubly occupied sigma UNO is removed, not one partner of the pi pair.
        self.assertEqual(selected, [4, 5, 6, 7, 8, 9])
        self.assertAlmostEqual(occupations[5], occupations[6], places=6)

        restricted = scf.RHF(mol).run()
        reference = mcscf.CASSCF(restricted, 6, 6)
        reference.verbose = 0
        from_candidate = mcscf.CASSCF(restricted, ncas, candidate['estimated_nelecas'])
        from_candidate.verbose = 0
        self.assertAlmostEqual(from_candidate.kernel(coefficient)[0], reference.kernel()[0], places=6)

    def test_active_space_probe_workflow_enables_instability_following(self):
        from pyscf_agent.backend.active_space_probe import build_molecular_active_space_probe_request

        request = build_molecular_active_space_probe_request({'task_type': 'molecular'})['request']
        module_config = request['workflow']['module_config']

        self.assertIs(module_config['molecular.active_space_probe']['follow_scf_instability'], True)
        self.assertIs(module_config['molecular.correlation_diagnostics']['scf_stability'], True)
        self.assertIs(request['restricted'], False)


class RoutingRuleRegressionTests(unittest.TestCase):
    """Rule defects found by the routing sensitivity analysis (revision 2026-11)."""

    BROKEN_SINGLET = {'broken_symmetry': True, 'spin_square': 1.0, 'alpha_beta_relevant': False}

    def _risk(self, spin_summary, **kwargs):
        from unittest.mock import patch
        from pyscf_agent.backend.correlation import molecular

        mf = FakeMeanField()
        with patch.object(molecular, '_reference_spin_symmetry_summary', return_value=spin_summary):
            return build_molecular_correlation_risk(
                mf, mf.mol, gap=None, scf_stability={'status': 'available', 'stable': True}, **kwargs,
            )

    def test_strong_physics_score_does_not_skip_broken_symmetry_uno_promotion(self):
        # The physics score alone is strong but the combined score is moderate;
        # the UNO rule used to be skipped exactly because physics was strong.
        risk = self._risk(
            self.BROKEN_SINGLET, spin_square=1.0,
            frontier_degeneracy={'status': 'available', 'score': 1.0},
            fractional_occupations=[{'occupation': value} for value in (2.0, 1.0, 1.0, 0.0)],
            correlated_natural_occupations=[2.0, 1.6, 0.4, 0.0],
        )
        self.assertGreaterEqual(risk['physics_score'], 0.67)
        self.assertLess(risk['overall_score'], 0.67)
        self.assertEqual(risk['level_reason'], 'uhf_broken_symmetry_uno')
        self.assertEqual(risk['routing_level'], 'strong')

    def test_failed_post_hf_routes_to_ccsd_only_if_not_already_attempted(self):
        for method, post_hf in (('ccsd', FakeCCSD(amplitude=0.01)), ('mp2', FakeMP2())):
            with self.subTest(method=method):
                post_hf.converged = False
                risk = self._risk(
                    {'broken_symmetry': False, 'spin_square': 0.0, 'alpha_beta_relevant': False},
                    spin_square=0.0, post_hf=post_hf,
                    frontier_degeneracy={'status': 'available', 'score': 0.0},
                    fractional_occupations=[{'occupation': value} for value in (2.0, 2.0, 0.0, 0.0)],
                    correlated_natural_occupations=[2.0, 1.9, 0.1, 0.0],
                )
                if method == 'ccsd':
                    self.assertEqual(risk['level_reason'], 'solver_nonconvergence')
                    self.assertNotEqual(risk['physics_level'], 'strong')
                    self.assertEqual(risk['routing_level'], 'strong')
                else:
                    self.assertEqual(risk['routing_level'], 'moderate')
                    self.assertEqual(risk['routing_reason'], 'validate_single_reference_with_ccsd_before_multireference_promotion')


if __name__ == '__main__':
    unittest.main()
