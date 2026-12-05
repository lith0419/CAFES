from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyscf_agent.backend.electronic_hamiltonian import ElectronicHamiltonian
from pyscf_agent.providers.block2.checkpoint import is_rebuildable_environment_file
from pyscf_agent.providers.block2.config import normalize_block2_options
from pyscf_agent.providers.block2.driver import _checkpoint_manifest, _prepare_restart_files


class Block2CheckpointStorageTests(unittest.TestCase):
    def test_partition_filter_preserves_wavefunction_and_orbital_files(self):
        for name in ('F0.PART.NPDM.LEFT.1', 'F0.PART.DMRG.RIGHT.9',
                     'F2.PART.INFO.NPDM.RIGHT.0', 'F0.PART.NPDM.LEFT.1.fpc'):
            self.assertTrue(is_rebuildable_environment_file(name), name)
        for name in ('GS-mps_info.bin', 'F0.MPS.GS.1', 'F0.PART.NPDM.NPDM.FRAG.1.fpc',
                     'optimized-mo-coeff.npy', 'F0.PART.OTHER.RIGHT.1'):
            self.assertFalse(is_rebuildable_environment_file(name), name)

    def test_compact_manifest_and_legacy_restart_keep_required_files(self):
        hamiltonian = ElectronicHamiltonian(
            n_orbitals=2, n_electrons=(1, 1), spin=0,
            core_energy=0.0, h1e=np.zeros((2, 2)), g2e=np.zeros((2, 2, 2, 2)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source'
            source.mkdir()
            required = ['GS-mps_info.bin', 'F0.MPS.GS.1', 'optimized-mo-coeff.npy']
            cache = 'F0.PART.NPDM.RIGHT.5'
            for name in required + [cache]:
                (source / name).write_bytes(name.encode())
            config = normalize_block2_options({'save_mps': True})
            manifest = _checkpoint_manifest(source, hamiltonian, config, 'su2', 'GS', {})
            self.assertEqual({entry['relative_path'] for entry in manifest['files']}, set(required))
            # Older saved reports may still list a cache which has been cleaned.
            manifest['files'].append({'relative_path': cache})
            (source / cache).unlink()
            restart_config = normalize_block2_options({
                'restart_manifest': manifest, 'restart_required': True,
            })
            destination = Path(tmp) / 'restart'
            applied, details = _prepare_restart_files(destination, hamiltonian, restart_config, 'su2')
            self.assertTrue(applied)
            self.assertEqual(set(details['copied_files']), set(required))
            for name in required:
                self.assertEqual((destination / name).read_bytes(), (source / name).read_bytes())
            (source / required[0]).unlink()
            with self.assertRaisesRegex(ValueError, 'checkpoint files are missing'):
                _prepare_restart_files(destination, hamiltonian, restart_config, 'su2')


if __name__ == '__main__':
    unittest.main()
