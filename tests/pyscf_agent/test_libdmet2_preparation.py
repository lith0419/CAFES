from __future__ import annotations

import copy
import importlib
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from pyscf_agent.contracts import task_spec_from_dict, task_spec_to_dict
from pyscf_agent.backend.runtime_context import store_runtime_context, clear_runtime_contexts
from pyscf_agent.embedding.transforms import transform_density_to_local, transform_one_body_to_local
from pyscf_agent.embedding.artifacts import read_embedding_hdf5
from pyscf_agent.executors.ssh_slurm import _request_attachments
from pyscf_agent.remote.rpc_cli import _materialize_attachments
from pyscf_agent.providers.libdmet2.preparation import (
    kpoint_reference, load_approved_periodic_dmet_subspace, prepare_periodic_dmet_subspace_artifacts,
)
from pyscf_agent.providers.libdmet2.module import execute_periodic_dmet, prepare_periodic_dmet_subspace
from pyscf_agent.workflow_modules.runtime import ModuleInvocation, WorkflowRuntimeError


def _task():
    return task_spec_from_dict({
        'task_type': 'periodic', 'method': {'name': 'hf', 'restricted': True},
        'periodic': {'density_fitting_method': 'gdf', 'exxdiv': 'none', 'kmesh': [1, 1, 1]},
        'solver': {'name': 'dmet'},
        'embedding': {'enabled': True, 'provider': 'libdmet2', 'localization_method': 'iao_pao'},
    })


class KPointReferenceTests(unittest.TestCase):
    def test_gamma_rhf_with_kpts_is_converted_without_rerunning_hf(self):
        from pyscf.pbc import gto, scf

        cell = gto.Cell(atom='H 0 0 0; H 0 0 0.8', a=np.eye(3) * 8,
                        basis='gth-szv', pseudo='gth-pbe', verbose=0).build()
        mean_field = scf.RHF(cell).density_fit()
        mean_field.mo_coeff = np.eye(2)
        mean_field.mo_energy = np.array([-1.0, 1.0])
        mean_field.mo_occ = np.array([2.0, 0.0])
        mean_field.converged = True
        mean_field.e_tot = -1.0
        self.assertTrue(hasattr(mean_field, 'kpts'))
        converted = kpoint_reference(mean_field)
        self.assertIsInstance(converted, scf.khf.KRHF)
        self.assertIs(converted.with_df, mean_field.with_df)
        self.assertEqual(converted.mo_coeff.shape, (1, 2, 2))
        np.testing.assert_array_equal(converted.make_rdm1()[0], mean_field.make_rdm1())
        self.assertEqual(mean_field.mo_coeff.shape, (2, 2))
        self.assertEqual(converted.e_tot, mean_field.e_tot)
        self.assertIs(kpoint_reference(converted), converted)
        converted.converged = False
        with self.assertRaisesRegex(ValueError, 'converged periodic HF'):
            kpoint_reference(converted)


class LibDMET2PreparationTests(unittest.TestCase):
    def setUp(self):
        # Keep extension modules loaded when the scoped fake modules restore sys.modules.
        importlib.import_module('h5py')
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.state = {'run_id': 'prepare', 'work_dir': self.directory.name, 'artifacts': []}
        self.overlap = np.array([np.diag([2.0, 0.5])])
        self.coefficients = np.array([np.diag([1 / np.sqrt(2), np.sqrt(2)])], dtype=complex)
        self.density = self.coefficients @ np.diag([2.0, 0.0]) @ self.coefficients.conj().swapaxes(-1, -2)
        self.hcore = np.array([np.diag([-1.0, 1.0])])
        self.fock = np.array([np.diag([-0.5, 1.5])])
        self.valence, self.virtual = [0], [1]
        self.mean_field = types.SimpleNamespace(
            kpts=np.zeros((1, 3)), converged=True,
            cell=types.SimpleNamespace(nelectron=2, ao_labels=lambda: ['0 H 1s', '1 H 1s']),
            get_ovlp=lambda: self.overlap,
            make_rdm1=lambda: self.density,
            get_hcore=lambda: self.hcore,
            get_fock=lambda: self.fock,
            to_kscf=lambda: self.mean_field,
        )
        self.context = {'mean_field': self.mean_field, 'cell': self.mean_field.cell, 'restricted': True}
        lo = types.ModuleType('libdmet2.lo')
        lo.make_lo = types.SimpleNamespace(get_iao=lambda *a, **kw: (self.coefficients, [], self.valence, self.virtual))
        system = types.ModuleType('libdmet2.system')
        system.lattice = types.SimpleNamespace(Lattice=lambda *a: types.SimpleNamespace(kpts=np.zeros((1, 3))))
        fake = types.ModuleType('libdmet2')
        fake.lo, fake.system = lo, system
        self.addCleanup(mock.patch.stopall)
        mock.patch.dict('sys.modules', {'libdmet2': fake, 'libdmet2.lo': lo, 'libdmet2.system': system}).start()
        mock.patch('pyscf_agent.providers.libdmet2.preparation.libdmet2_availability', return_value={'available': True, 'source_sha256': 'test-source'}).start()

    def _approved(self, task=None):
        task = task or _task()
        prepared = prepare_periodic_dmet_subspace_artifacts(self.state, task, self.context)
        payload = task_spec_to_dict(task)
        payload.update(prepared['task_spec_patch'])
        payload['embedding']['approved'] = True
        return task_spec_from_dict(payload), prepared

    def _multiple_fragments(self):
        self.overlap = np.array([np.diag([2.0, 0.5, 1.0, 1.5])])
        self.coefficients = np.array([np.diag(1 / np.sqrt(self.overlap[0].diagonal()))], dtype=complex)
        self.density = self.coefficients @ np.diag([2.0, 0.0, 2.0, 0.0]) @ self.coefficients.conj().swapaxes(-1, -2)
        self.hcore = np.array([np.diag([-2.0, 0.5, -1.0, 1.0])])
        self.fock = self.hcore + 0.1 * np.eye(4)
        self.valence, self.virtual = [0, 2], [1, 3]
        self.mean_field.cell.nelectron = 4
        self.mean_field.cell.ao_labels = lambda: ['0 H 1s', '0 H 2s', '1 H 1s', '1 H 2s']
        task = _task()
        task.embedding.fragments = [
            {'fragment_id': 'left', 'label': 'Left', 'orbital_indices': [0, 1]},
            {'fragment_id': 'right', 'label': 'Right', 'orbital_indices': [2, 3]},
        ]
        return task

    def test_review_and_approval_round_trip_preserves_complex_basis(self):
        task, prepared = self._approved()
        self.assertEqual(prepared['audit']['approval']['status'], 'pending')
        loaded = load_approved_periodic_dmet_subspace(self.state, task, self.context)
        np.testing.assert_allclose(loaded['coefficients'], self.coefficients)
        self.assertEqual(loaded['orbital_partition'], {'core': [], 'valence': [0], 'virtual': [1]})
        self.assertEqual(loaded['fragments'][0]['orbital_indices'], [0, 1])
        self.assertTrue(task.embedding.audit_artifact['sha256'])

    def test_multiple_fragment_review_records_membership_and_reference_populations(self):
        task, prepared = self._approved(self._multiple_fragments())
        review = prepared['audit']['fragment_partition']
        self.assertEqual(review['policy'], 'disjoint_complete_unit_cell')
        self.assertEqual(review['fragment_count'], 2)
        self.assertEqual([f['valence_orbital_indices'] for f in review['fragments']], [[0], [2]])
        self.assertEqual([f['virtual_orbital_indices'] for f in review['fragments']], [[1], [3]])
        np.testing.assert_allclose([f['reference_population'] for f in review['fragments']], [2.0, 2.0])
        for field in ('reference_artifact', 'localized_subspace_artifact', 'localized_hamiltonian_artifact'):
            metadata = read_embedding_hdf5(getattr(task.embedding, field)['path'])['metadata']
            self.assertEqual(metadata['provenance']['fragment_partition_sha256'], review['sha256'])
        loaded = load_approved_periodic_dmet_subspace(self.state, task, self.context)
        self.assertEqual(loaded['fragments'], task.embedding.fragments)

    def test_valid_partition_changes_after_review_are_rejected(self):
        task, _ = self._approved(self._multiple_fragments())
        swapped_members = copy.deepcopy(task.embedding.fragments)
        swapped_members[0]['orbital_indices'] = [0, 3]
        swapped_members[1]['orbital_indices'] = [1, 2]
        renamed = copy.deepcopy(task.embedding.fragments)
        renamed[0]['fragment_id'] = 'changed'
        merged = [{'fragment_id': 'unit-cell', 'label': 'Full cell', 'orbital_indices': [0, 1, 2, 3]}]
        for fragments in (swapped_members, renamed, merged, list(reversed(task.embedding.fragments))):
            changed = copy.deepcopy(task)
            changed.embedding.fragments = fragments
            with self.subTest(fragments=fragments), self.assertRaisesRegex(ValueError, 'fragments changed'):
                load_approved_periodic_dmet_subspace(self.state, changed, self.context)

    def test_virtual_only_fragment_is_rejected_during_preparation(self):
        task = self._multiple_fragments()
        task.embedding.fragments[0]['orbital_indices'] = [0, 2]
        task.embedding.fragments[1]['orbital_indices'] = [1, 3]
        with self.assertRaisesRegex(ValueError, 'at least one valence'):
            prepare_periodic_dmet_subspace_artifacts(self.state, task, self.context)

    def test_remote_multiple_fragment_review_keeps_four_inputs_and_partition_identity(self):
        task, prepared = self._approved(self._multiple_fragments())
        payload = task_spec_to_dict(task)
        attachments = _request_attachments(payload)
        self.assertEqual(len(attachments), 4)
        staged = _materialize_attachments(copy.deepcopy(payload), attachments, Path(self.directory.name) / 'remote-multi')
        remote_task = task_spec_from_dict(staged)
        loaded = load_approved_periodic_dmet_subspace(self.state, remote_task, self.context)
        self.assertEqual(loaded['fragments'], task.embedding.fragments)
        self.assertEqual(prepared['audit']['fragment_partition']['fragment_count'], 2)

    def test_changed_reference_is_rejected(self):
        task, _ = self._approved()
        task.periodic.basis = 'a-different-basis'
        with self.assertRaisesRegex(ValueError, 'different reference'):
            load_approved_periodic_dmet_subspace(self.state, task, self.context)

    def test_changed_hf_branch_is_rejected(self):
        task, _ = self._approved()
        self.density = self.coefficients @ np.diag([0.0, 2.0]) @ self.coefficients.conj().swapaxes(-1, -2)
        with self.assertRaisesRegex(ValueError, 'density differs'):
            load_approved_periodic_dmet_subspace(self.state, task, self.context)

    def test_tampered_artifact_is_rejected(self):
        task, _ = self._approved()
        with Path(task.embedding.localized_subspace_artifact['path']).open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            load_approved_periodic_dmet_subspace(self.state, task, self.context)

    def test_changed_provider_source_is_rejected(self):
        task, _ = self._approved()
        with mock.patch('pyscf_agent.providers.libdmet2.preparation.libdmet2_availability', return_value={'source_sha256': 'changed'}):
            with self.assertRaisesRegex(ValueError, 'source identity changed'):
                load_approved_periodic_dmet_subspace(self.state, task, self.context)

    def test_incomplete_or_overlapping_fragments_are_rejected(self):
        for indices in ([0], [0, 0], [0, 1, 1]):
            task = _task()
            task.embedding.fragments = [{'fragment_id': 'bad', 'orbital_indices': indices}]
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, 'exactly once'):
                prepare_periodic_dmet_subspace_artifacts(self.state, task, self.context)

    def test_remote_staging_preserves_hashes_and_approval_binding(self):
        task, _ = self._approved()
        payload = task_spec_to_dict(task)
        attachments = _request_attachments(payload)
        self.assertEqual(len(attachments), 4)
        staged = _materialize_attachments(copy.deepcopy(payload), attachments, Path(self.directory.name) / 'remote')
        for field in ('audit_artifact', 'reference_artifact', 'localized_subspace_artifact', 'localized_hamiltonian_artifact'):
            self.assertNotEqual(staged['embedding'][field]['path'], payload['embedding'][field]['path'])
            self.assertEqual(staged['embedding'][field]['sha256'], payload['embedding'][field]['sha256'])
        loaded = load_approved_periodic_dmet_subspace(self.state, task_spec_from_dict(staged), self.context)
        np.testing.assert_allclose(loaded['coefficients'], self.coefficients)

    def test_approved_input_failure_never_reports_hf_energy_as_dmet(self):
        task, _ = self._approved()
        task.embedding.localized_subspace_artifact['sha256'] = 'tampered'
        self._assert_failed_module(task, execute_periodic_dmet, 'approved_subspace_validation')

    def test_subspace_preparation_failure_clears_correlated_energy(self):
        with mock.patch('pyscf_agent.providers.libdmet2.module.prepare_periodic_dmet_subspace_artifacts', side_effect=ValueError('invalid IAO basis')):
            self._assert_failed_module(_task(), prepare_periodic_dmet_subspace, 'subspace_preparation')

    def _assert_failed_module(self, task, handler, stage):
        self.addCleanup(clear_runtime_contexts)
        state = copy.deepcopy(self.state)
        state['task_spec'] = task_spec_to_dict(task)
        state['module_context_ref'] = store_runtime_context('prepare', 0, self.context)
        state['_module_results'] = {
            'task_type': 'periodic', 'method': 'hf', 'energy': -1.0, 'final_energy': -1.0, 'converged': True,
        }
        invocation = ModuleInvocation('test', 'embedding.libdmet2.dmet', 'test', 'task.execute', {})
        with self.assertRaises(WorkflowRuntimeError) as caught:
            handler(state, invocation)
        result = caught.exception.state['structured_results']
        self.assertIsNone(result['energy'])
        self.assertIsNone(result['final_energy'])
        self.assertFalse(result['converged'])
        self.assertEqual(result['reference_energy'], -1.0)
        self.assertEqual(result['periodic_dmet']['failure_stage'], stage)


class NeutralEmbeddingTransformTests(unittest.TestCase):
    def test_complex_nonorthogonal_ao_basis_preserves_density_and_operator(self):
        overlap = np.diag([2.0, 0.5])
        rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
        coeff = np.diag([1 / np.sqrt(2), np.sqrt(2)]) @ rotation
        occupations = np.diag([1.7, 0.3])
        density = coeff @ occupations @ coeff.conj().T
        operator = np.array([[1, 0.2j], [-0.2j, 2]])
        np.testing.assert_allclose(transform_density_to_local(density, coeff, overlap), occupations, atol=1e-14)
        np.testing.assert_allclose(transform_one_body_to_local(operator, coeff), coeff.conj().T @ operator @ coeff)
        self.assertAlmostEqual(np.trace(density @ overlap).real, 2.0)

    def test_spin_kpoint_layout_and_overlap_validation(self):
        density = np.broadcast_to(np.diag([0.7, 0.3]), (2, 3, 2, 2))
        coefficients = np.broadcast_to(np.eye(2), density.shape)
        overlap = np.broadcast_to(np.eye(2), (3, 2, 2))
        np.testing.assert_allclose(transform_density_to_local(density, coefficients, overlap, layout='spin_kpoint'), density)
        np.testing.assert_allclose(
            transform_density_to_local(density[:, 0], np.eye(2), overlap[0], layout=' SPIN '),
            density[:, 0],
        )
        with self.assertRaisesRegex(ValueError, 'k-point'):
            transform_density_to_local(density, coefficients, overlap[:2], layout='spin_kpoint')


if __name__ == '__main__':
    unittest.main()
