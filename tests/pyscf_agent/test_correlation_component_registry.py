"""The registered diagnostic contract lists exactly the components the risk builder emits."""
import inspect
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pyscf_agent.backend.correlation import molecular, scoring
from pyscf_agent.registry import default_registry


def _emitted_components():
    source = inspect.getsource(molecular.build_molecular_correlation_risk)
    found = {'physics': set(), 'solver': set()}
    for kind, name in re.findall(r"(physics|solver)_components\.append\(\{\s*'name': '([a-z0-9_]+)'", source):
        found[kind].add(name)
    return found


class CorrelationComponentRegistryTests(unittest.TestCase):
    def test_registry_lists_every_emitted_component_in_its_category(self):
        capability = default_registry().capability('correlation_diagnostics', namespace='molecular.workflow_option')
        contract = capability.metadata['diagnostic_contract']
        emitted = _emitted_components()
        self.assertTrue(emitted['physics'] and emitted['solver'])
        self.assertEqual(set(contract['physics_components']), emitted['physics'])
        self.assertEqual(set(contract['solver_stress_components']), emitted['solver'])

    def test_registered_weights_cover_all_scored_components_and_keep_published_values(self):
        policy = scoring.correlation_scoring_policy()
        self.assertEqual(policy['physics_component_weights'], {
            'homo_lumo_gap': 0.30,
            'frontier_orbital_degeneracy': 0.16,
            'many_body_low_energy_manifold': 0.30,
            'mean_field_fractional_occupations': 0.18,
            'correlated_natural_occupations': 0.34,
        })
        self.assertEqual(policy['solver_stress_component_weights'], {
            'nonphysical_correlated_density': 0.30,
            'scf_convergence': 0.20,
            'spin_contamination': 0.22,
            'unrestricted_spin_symmetry_breaking': 0.28,
            'scf_stability': 0.28,
            'post_hf_convergence': 0.16,
            'ccsd_t1_d1': 0.26,
            'max_double_excitation_amplitude': 0.22,
            'correlation_energy_stress': 0.12,
        })
        thresholds = policy['molecular_thresholds']
        self.assertEqual(
            [thresholds[key] for key in (
                'ccsd_t1_warning_restricted', 'ccsd_t1_warning_open_shell', 'ccsd_t1_promotion',
                'ccsd_d1_warning', 'ccsd_d1_promotion', 'uno_promotion',
                'correlated_natural_occupation_moderate', 'correlated_natural_occupation_strong',
            )],
            [0.02, 0.04, 0.05, 0.05, 0.10, 0.50, 0.50, 0.80],
        )
        policy['physics_component_weights']['homo_lumo_gap'] = 0.50
        self.assertEqual(scoring.correlation_scoring_policy()['physics_component_weights']['homo_lumo_gap'], 0.30)

    def test_risk_builder_uses_registered_component_weights(self):
        policy = scoring.correlation_scoring_policy()
        policy['physics_component_weights']['homo_lumo_gap'] = 0.16
        with patch.object(molecular, 'correlation_scoring_policy', return_value=policy):
            risk = molecular.build_molecular_correlation_risk(
                SimpleNamespace(), SimpleNamespace(spin=0), gap=0.0,
                frontier_degeneracy={'status': 'available', 'score': 0.0},
            )
        self.assertEqual(risk['physics_score'], 0.5)

    def test_registry_rejects_nonpositive_weights_and_unordered_thresholds(self):
        class RegistryWithModifiedPolicy:
            def capability(self, name, *, namespace):
                if name == 'correlation_risk_scoring':
                    return SimpleNamespace(metadata=policy)
                return default_registry().capability(name, namespace=namespace)

        for group, key, value, message in (
            ('physics_component_weights', 'homo_lumo_gap', 0.0, 'physics_component_weights'),
            ('solver_stress_component_weights', 'scf_stability', -0.1, 'solver_stress_component_weights'),
            ('molecular_thresholds', 'ccsd_t1_promotion', 0.03, 'unordered molecular thresholds'),
        ):
            with self.subTest(group=group):
                policy = scoring.correlation_scoring_policy()
                policy[group][key] = value
                with patch('pyscf_agent.registry.default_registry', return_value=RegistryWithModifiedPolicy()):
                    with self.assertRaisesRegex(RuntimeError, message):
                        scoring._registered_policy.__wrapped__()


if __name__ == '__main__':
    unittest.main()
