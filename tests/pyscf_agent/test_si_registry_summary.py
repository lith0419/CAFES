import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from pyscf_agent.backend.correlation.scoring import correlation_scoring_policy
from pyscf_agent.registry import default_registry
from tools import si_registry_summary


class SIRegistryExportTests(unittest.TestCase):
    def test_correlation_listing_preserves_diagnostic_components_and_weights(self):
        entry = si_registry_summary.collect_listings()[0]['entry']
        registry = default_registry()
        contract = registry.capability(entry['id']).metadata['diagnostic_contract']
        self.assertEqual(entry['metadata']['diagnostic_contract'], contract)
        self.assertIn('many_body_low_energy_manifold', contract['physics_components'])
        self.assertIn('nonphysical_correlated_density', contract['solver_stress_components'])

        exported_scoring = entry['metadata']['correlation_risk_scoring']
        self.assertEqual(exported_scoring, {
            'id': 'study.policy.correlation_risk_scoring',
            **correlation_scoring_policy(),
        })
        self.assertEqual(
            set(exported_scoring['physics_component_weights']),
            set(contract['physics_components']) - {'open_shell'},
        )
        self.assertEqual(
            set(exported_scoring['solver_stress_component_weights']),
            set(contract['solver_stress_components']),
        )

    def test_latex_has_four_listings_with_live_selected_fields(self):
        sections = si_registry_summary.render_listings_latex(
            si_registry_summary.collect_listings()
        ).strip().removesuffix(r'\end{lstlisting}').split(r'\end{lstlisting}')
        self.assertEqual(len(sections), 4)
        expected_sections = [
            ('lst:correlation_diagnostics', 'molecular.workflow_option.correlation_diagnostics',
             'diagnostic_contract'),
            ('lst:block2_dmrg', 'molecular.active_space_solver.block2_dmrg',
             'casscf_state_averaging'),
            ('lst:grid_refinement', 'study.policy.grid_refinement', 'convergence_retry_sequence_field'),
            ('lst:energy_stratified_frames', 'postprocessing.action.select_energy_stratified_frames',
             'parameters'),
        ]
        registry = default_registry()
        for section, (label, capability_id, metadata_key) in zip(sections, expected_sections, strict=True):
            with self.subTest(label=label):
                header, body = section.split('\n]\n', maxsplit=1)
                self.assertTrue(header.lstrip().startswith(r'\begin{lstlisting}['))
                self.assertIn(f'label={{{label}}}', header)
                entry = json.loads(body)
                self.assertEqual(entry['id'], capability_id)
                capability = registry.capability(capability_id)
                self.assertEqual(entry['metadata'][metadata_key], capability.metadata[metadata_key])
                self.assertIn('label', entry)
                self.assertNotIn('ui_visibility', entry)

    def test_cli_json_preserves_summary_default_and_exports_listings_on_request(self):
        for arguments in (
            ['--format', 'json'],
            ['--section', 'listings', '--format', 'json'],
        ):
            with self.subTest(arguments=arguments), patch.object(sys, 'argv', ['si_registry_summary', *arguments]):
                with redirect_stdout(io.StringIO()) as output:
                    si_registry_summary.main()
                exported = json.loads(output.getvalue())
                if '--section' in arguments:
                    self.assertEqual(len(exported), 4)
                    self.assertEqual(exported[-1]['label'], 'lst:energy_stratified_frames')
                else:
                    self.assertEqual(exported['executable'], sum(exported['executable_by_domain'].values()))
                    self.assertIn('curated_pages', exported)


if __name__ == '__main__':
    unittest.main()
