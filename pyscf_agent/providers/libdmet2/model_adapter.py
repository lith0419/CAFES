"""Native libDMET2 driver for translated Hubbard models.

The native RDMET/UDMET kernel owns embedding and chemical-potential iterations.
Adapter hooks preserve the campaign's auxiliary-potential, bath and energy
conventions, and independently retain the evidence needed to qualify a result.
"""

from __future__ import annotations

import copy
from contextlib import redirect_stderr, redirect_stdout
import json
import math
from pathlib import Path
import tempfile
import traceback
import types

from .. import close_temporary_scf_checkpoint
from .availability import libdmet2_availability
from .evidence import real_scalar, audit_restricted_density
from .runtime import LibDMET2ExecutionError, NATIVE_EXECUTION_LOCK, native_context, checkpoint_files


def _spin_density(density, *, populations=None, name='spin density'):
    import numpy as np
    rho = np.asarray(density)
    if rho.ndim != 3 or rho.shape[0] != 2 or rho.shape[-1] != rho.shape[-2]:
        raise ValueError(name + ' must have shape [2, norb, norb]')
    if not np.all(np.isfinite(rho)):
        raise ValueError(name + ' is nonfinite')
    residual = float(np.max(np.abs(rho - rho.conj().swapaxes(-1, -2))))
    counts = [real_scalar(np.trace(block), name + ' trace') for block in rho]
    if residual > 1e-7:
        raise ValueError(name + ' is not Hermitian')
    if populations is not None and max(abs(a - b) for a, b in zip(counts, populations)) > 1e-5:
        raise ValueError(name + ' does not preserve its spin electron sector')
    return {'spin_electron_counts': counts, 'electron_count': sum(counts),
            'hermiticity_residual': residual, 'density_convention': 'spin_resolved'}


def audit_model_density(density, *, restricted=False, populations=None, name='density'):
    if not restricted:
        return _spin_density(density, populations=populations, name=name)
    import numpy as np
    rho = np.asarray(density)
    if rho.ndim == 3 and rho.shape[0] == 1:
        rho = rho[0]
    count = real_scalar(np.trace(rho), name + ' trace') if populations is None else float(sum(populations))
    result = audit_restricted_density(rho, nelec=count, name=name)
    result['spin_electron_counts'] = [result['electron_count'] / 2] * 2
    return result


def get_beta_policy(configuration):
    options = configuration.get('impurity_solver_options') or {}
    shared = configuration['impurity_solver'] == 'ccsd' or (
        configuration['impurity_solver'] == 'fci' and 'beta' in options)
    beta = float(options.get('beta', 1000.0)) if options.get('smearing', True) else math.inf
    return {'lattice': beta if shared else math.inf,
            'fit': beta if shared else 1000.0, 'impurity': beta if shared else math.inf}


def native_fit_residual(value):
    """Convert the native squared objective to legacy per-spin density units."""
    cost = real_scalar(value, 'native density fitting objective')
    if cost < 0:
        raise ValueError('Density fitting objective must be nonnegative')
    return math.sqrt(cost) * .5


def _private_function(function, replacements):
    cloned = types.FunctionType(function.__code__, dict(function.__globals__, **replacements),
        function.__name__, function.__defaults__, function.__closure__)
    cloned.__kwdefaults__ = function.__kwdefaults__
    return cloned


def configure_model_occupations(native):
    """Fix native empty/full occupation boundaries without global mutations.

    The private mean-field module view is shared by this instance's lattice
    solve and density fit. Capture the actual lattice Fermi level separately
    from the impurity chemical-potential shift stored in native.mu_glob.
    """
    import numpy as np
    from libdmet2.mean_field import mfd

    def get_occ(energy, nelec, beta, mu0=0.0, **kwargs):
        energy = np.asarray(energy)
        if np.ndim(nelec):
            initial = np.broadcast_to(mu0, (2,))
            values = [get_occ(energy[s], nelec[s], beta, mu0=initial[s], **kwargs) for s in range(2)]
            return tuple(np.asarray([value[index] for value in values]) for index in range(3))
        count = float(nelec)
        if abs(count) < 1e-10:
            return np.zeros_like(energy), -math.inf, 0.
        if abs(count-energy.size) < 1e-10:
            return np.ones_like(energy), math.inf, 0.
        return mfd.get_occ(energy, nelec, beta, mu0=mu0, **kwargs)

    proxy = types.SimpleNamespace(**mfd.__dict__)
    proxy.get_occ = proxy.assign_occ = proxy.assignocc = get_occ
    for name in ('rhf_1shot', 'uhf_1shot'):
        function = _private_function(getattr(mfd, name), {'get_occ': get_occ})

        def one_shot(*args, _function=function, **kwargs):
            result = _function(*args, **kwargs)
            mu = np.asarray(result['mu'])
            native._model_lattice_mu = [float(value) if math.isfinite(value) else None for value in mu.flat]
            if mu.ndim == 0:
                native._model_lattice_mu = native._model_lattice_mu[0]
            return result

        setattr(proxy, name, one_shot)
    for name in ('solve_mf', 'fit_vcor_full'):
        method = getattr(native, name)
        function = _private_function(method.__func__, {'mfd': proxy})
        setattr(native, name, types.MethodType(function, native))


def physical_mean_field_energy(native, returned):
    """Evaluate physical HF energy at the auxiliary lattice density."""
    import numpy as np
    rho = np.asarray(native.rdm1_mf)
    vj, vk = native.mf.get_jk(dm_kpts=rho)
    vhf = vj - .5*vk if native.restricted else np.asarray(vj).sum(axis=0)-vk
    operator = native.hcore_lo + .5*vhf
    energy = np.sum(operator * rho.swapaxes(-1, -2)) / native.nkpts + native.h0
    native.e_mf = real_scalar(energy, 'physical mean-field energy')
    return tuple(returned[:-1]) + (native.e_mf,)


def _hybrid_diis_class():
    import numpy as np
    from pyscf import lib
    from pyscf.scf import diis

    class HybridDIIS(lib.diis.DIIS):
        def __init__(self, mf, filename=None):
            super().__init__(mf, filename)
            self.adiis, self.cdiis = diis.ADIIS(mf), diis.CDIIS(mf)
            self.adiis.space = self.cdiis.space = mf.diis_space
            values, vectors = np.linalg.eigh(mf.get_ovlp())
            if np.any(values <= 0):
                raise ValueError('CCSD impurity requires positive-definite overlap')
            self.orthogonalizer = (vectors / np.sqrt(values)[..., None, :]) @ vectors.conj().swapaxes(-1, -2)
            self.cdiis.Corth = self.orthogonalizer

        def update(self, s, d, f, mf, h1e, vhf, *args, **kwargs):
            residual = diis.get_err_vec(s, d, f, self.orthogonalizer)
            rms = float(np.linalg.norm(residual) / np.sqrt(residual.size))
            weight = float(np.clip((1e-2-rms)/(1e-2-1e-4), 0., 1.))
            fa = self.adiis.update(s, d, f, mf, h1e, vhf, *args, **kwargs)
            fc = self.cdiis.update(s, d, f, mf, h1e, vhf, *args, **kwargs)
            return (1-weight)*fa + weight*fc

    return HybridDIIS


def _compatible_uhf_method(original, *, restricted=False, hybrid=False):
    """Use a private UIHF subclass for PySCF's optional orthogonalizer argument.

    The upstream SCF method constructs UIHF internally. A private function
    globals mapping changes that factory for this solver instance only; the
    installed provider class and other calculations remain untouched.
    """
    if not isinstance(original, types.MethodType):
        return original
    function = original.__func__
    factory_name = 'RHF' if restricted else 'UIHF'
    ui_class = function.__globals__.get(factory_name)
    if ui_class is None:
        return original

    class CompatibleUIHF(ui_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if hybrid:
                self.DIIS = _hybrid_diis_class()

        def eig(self, fock, overlap, x=None):
            if restricted:
                from pyscf.scf.hf import RHF
                return RHF.eig(self, fock, overlap, x=x)
            if x is None:
                return super().eig(fock, overlap)
            from pyscf.scf.uhf import UHF
            return UHF.eig(self, fock, overlap, x=x)

    globals_copy = dict(function.__globals__, **{factory_name: CompatibleUIHF})
    compatible = types.FunctionType(function.__code__, globals_copy, function.__name__,
                                    function.__defaults__, function.__closure__)
    compatible.__kwdefaults__ = function.__kwdefaults__
    return types.MethodType(compatible, original.__self__)


class _AuditedModelSolver:
    def __init__(self, native, *, solver_name='fci', restricted=False, impurity_scf_diis=True):
        self.native = native
        self.solver_name = solver_name
        self.restricted = restricted
        self.calls = []
        self.energy_evaluations = []
        self.scf_records = []
        if solver_name == 'block2_dmrg':
            return
        method = 'RHF' if restricted else 'UHF'
        original = _compatible_uhf_method(getattr(native.scfsolver, method), restricted=restricted,
                                          hybrid=solver_name == 'ccsd' and impurity_scf_diis)

        def guarded_uhf(*args, **kwargs):
            kwargs['diis'] = impurity_scf_diis
            newton = getattr(native.scfsolver, 'newton_ah', False)
            # PySCF Newton orbital rotations require an occupied orbital.
            # The ordinary native RHF kernel also handles the vacuum exactly.
            if restricted and len(args) > 1 and args[1] == 0:
                native.scfsolver.newton_ah = False
            try:
                energy, density = original(*args, **kwargs)
            finally:
                native.scfsolver.newton_ah = newton
            record = {'converged': bool(getattr(native.scfsolver._scf, 'converged', False)),
                      'energy': real_scalar(energy, 'impurity SCF energy')}
            if 'beta' in kwargs or hasattr(native, 'beta'):
                beta = kwargs.get('beta', getattr(native, 'beta', None))
                record['beta'] = None if beta == math.inf else real_scalar(beta, 'impurity SCF beta')
            self.scf_records.append(record)
            audit_model_density(density, restricted=restricted, name='preliminary impurity SCF density')
            if solver_name == 'ccsd':
                import numpy as np
                mf = native.scfsolver._scf
                fock = mf.get_fock(dm=mf.make_rdm1(), diis=None, cycle=-1, level_shift_factor=0)
                gradient = float(np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)))
                tolerance = mf.conv_tol_grad or math.sqrt(mf.conv_tol)
                record.update(gradient_norm=gradient if math.isfinite(gradient) else None, gradient_tolerance=tolerance,
                              diis='adiis_cdiis' if impurity_scf_diis else 'disabled')
                record['converged'] = record['converged'] and math.isfinite(gradient) and gradient < tolerance
            if not record['converged']:
                message = 'libDMET2 preliminary impurity ' + method + ' did not converge'
                if solver_name != 'fci':
                    raise RuntimeError(message)
                import numpy as np
                mf = native.scfsolver._scf
                coefficients = np.asarray(mf.mo_coeff)
                overlap = np.asarray(mf.get_ovlp())
                if (coefficients.ndim != (2 if restricted else 3)
                        or coefficients.shape[-2:] != overlap.shape[-2:]
                        or not np.all(np.isfinite(coefficients))
                        or not np.allclose(coefficients.conj().swapaxes(-1, -2) @ overlap @ coefficients,
                                           np.eye(coefficients.shape[-1]), atol=1e-7, rtol=0)):
                    raise ValueError('FCI requires a complete orthonormal set of finite preliminary orbitals')
                record['warning'] = message + '; continuing full FCI with the available orbitals'
                print('WARNING: ' + record['warning'], file=native.scfsolver.mol.stdout)
            return energy, density

        setattr(native.scfsolver, method, guarded_uhf)

    def __getattr__(self, name):
        return getattr(self.native, name)

    def run(self, ham, *, nelec, spin=0, **kwargs):
        import numpy as np
        record = {'call': len(self.calls) + 1, 'converged': False}
        self.calls.append(record)
        start = len(self.scf_records)
        try:
            number, sz = real_scalar(nelec, 'embedding electron count'), real_scalar(spin, 'embedding spin')
            if number != int(number) or sz != int(sz) or (int(number) + int(sz)) % 2:
                raise ValueError('Embedding electron count and spin must define an integer spin sector')
            populations = [(number + sz) / 2, (number - sz) / 2]
            if min(populations) < 0 or max(populations) > ham.norb:
                raise ValueError('Embedding spin sector exceeds orbital capacity')
            if self.restricted and sz != 0:
                raise ValueError('Restricted embedding requires spin zero')
            projected = audit_model_density(kwargs.get('dm0'), restricted=self.restricted,
                                             name='projected mean-field density')
            record.update(nelec=int(number), spin=int(sz), embedding_orbital_count=int(ham.norb),
                          projected_spin_electron_counts=projected['spin_electron_counts'])
            # PySCF's current UHF linear-dependency check accepts one spatial
            # overlap. Native unrestricted integrals retain two equal blocks.
            overlap = np.asarray(ham.ovlp)
            if overlap.ndim == 3:
                if overlap.shape[1:] != (ham.norb, ham.norb) or not np.allclose(overlap, overlap[0], atol=1e-10, rtol=0):
                    raise ValueError('UHF embedding requires one common spatial overlap')
                ham = copy.copy(ham)
                ham.ovlp = np.array(overlap[0], copy=True)
            density, energy = self.native.run(ham, nelec=nelec, spin=spin, **kwargs)
            record.update(audit_model_density(density, restricted=self.restricted, populations=populations,
                                               name=self.solver_name + ' density'))
            if self.solver_name != 'ccsd':
                occupations = np.linalg.eigvalsh(density)
                if occupations.min() < -1e-7 or occupations.max() > (2 if self.restricted else 1) + 1e-7:
                    raise ValueError('Correlated natural occupations lie outside physical bounds')
            record['energy'] = real_scalar(energy, self.solver_name + ' energy')
            ci = self.native if self.solver_name == 'block2_dmrg' else self.native.cisolver
            record['solver_converged'] = bool(np.all(getattr(ci, 'converged', False)))
            records = self.scf_records[start:]
            record['scf_required'] = self.solver_name == 'ccsd'
            record['scf_converged'] = self.solver_name == 'block2_dmrg' or (bool(records) and all(item['converged'] for item in records))
            if self.solver_name == 'ccsd':
                record['lambda_converged'] = bool(getattr(ci, 'converged_lambda', False))
            if self.solver_name == 'block2_dmrg':
                record['block2_details'] = copy.deepcopy(self.native.summary())
            record['converged'] = (not record['scf_required'] or record['scf_converged']) and record['solver_converged'] and record.get('lambda_converged', True)
            if not record['converged']:
                raise RuntimeError('libDMET2 impurity ' + self.solver_name.upper() + ' did not converge')
            return density, energy
        except Exception as exc:
            record['error'] = str(exc)
            raise
        finally:
            if self.solver_name != 'block2_dmrg':
                close_temporary_scf_checkpoint(getattr(self.native.scfsolver, '_scf', None))
            record['preliminary_scf'] = copy.deepcopy(self.scf_records[start:])

    def run_dmet_ham(self, *args, **kwargs):
        if not self.calls or not self.calls[-1]['converged']:
            raise RuntimeError('Physical energy requires a converged FCI/CCSD/DMRG state')
        energy = real_scalar(self.native.run_dmet_ham(*args, **kwargs), 'physical DMET fragment energy')
        self.energy_evaluations.append({'energy': energy, 'solver_call': len(self.calls), 'valid': True})
        return energy

    def make_spin_rdm2(self):
        import numpy as np
        rdm2 = np.asarray(self.native.make_rdm2(ao_repr=True))
        return rdm2[None] if self.restricted and rdm2.ndim == 4 else rdm2


class _AuditedModelFCI(_AuditedModelSolver):
    """Compatibility name for the initial unrestricted FCI adapter tests."""


class _NativeBlock2Bridge:
    """Adapt native Integral objects to the independent CAFES block2 driver."""
    def __init__(self, configuration, scratch_directory, fragment_id):
        from ..libdmet.block2_impurity import Block2DmetImpuritySolver
        self.restricted = configuration['reference'] == 'restricted'
        self.driver = Block2DmetImpuritySolver(restricted=self.restricted, spin=configuration['libdmet_sz'],
            options=configuration.get('impurity_solver_options') or {},
            scratch_directory=str(scratch_directory), solver_id=fragment_id)
        self.last_sector = None
        self.converged = False

    @staticmethod
    def _full_integral(ham):
        from libdmet2.solver.ao2mo import restore_ham
        return restore_ham(ham, 1, in_place=False)

    def run(self, ham, *, nelec, spin=0, **kwargs):
        import numpy as np
        from types import SimpleNamespace
        ham = self._full_integral(ham)
        sector = (ham.norb, int(nelec), int(spin))
        if self.last_sector is not None and self.last_sector != sector:
            self.driver._restart_manifest = None
            self.driver._fixed_orbital_order = None
        self.last_sector = sector
        self.driver.Sz = int(spin)
        view = SimpleNamespace(norb=ham.norb, H0=ham.h0,
            H1={'cd': np.asarray(ham.h1)[None] if self.restricted else ham.h1},
            H2={'ccdd': np.asarray(ham.h2)[None] if self.restricted else ham.h2})
        density, energy = self.driver.run(view, nelec=nelec)
        convergence = self.driver.summary().get('convergence', {})
        self.converged = bool(self.driver.converged and convergence.get('energy_converged')
                              and convergence.get('discarded_weight_converged'))
        if not self.converged:
            raise RuntimeError('block2 requires converged energy and discarded weight for every impurity call')
        self.nelec = ((nelec+spin)//2, (nelec-spin)//2)
        return density[0]*2 if self.restricted else density, energy

    def run_dmet_ham(self, ham, **kwargs):
        import numpy as np
        ham = self._full_integral(ham)
        rho, gamma = self.driver.onepdm, self.driver.twopdm
        if self.restricted:
            value = 2*np.einsum('pq,qp', ham.h1, rho[0]) + .5*np.einsum('pqrs,pqrs', ham.h2, gamma[0])
        else:
            value = np.einsum('spq,sqp', ham.h1, rho)
            value += .5*np.einsum('spqrs,spqrs', ham.h2[:2], gamma[:2])
            value += np.einsum('pqrs,pqrs', ham.h2[2], gamma[2])
        return real_scalar(value + ham.h0, 'block2 physical energy')

    def make_rdm2(self, *, ao_repr=True):
        if not ao_repr:
            raise ValueError('block2 stores density in the embedding basis only')
        return self.driver.twopdm[0] if self.restricted else self.driver.twopdm

    def summary(self):
        return self.driver.summary()


def create_model_impurity_solver(configuration, *, output, scratch_directory, fragment_id='impurity-0'):
    if not isinstance(fragment_id, str) or not fragment_id or any(
            not (character.isascii() and (character.isalnum() or character in '_-'))
            for character in fragment_id):
        raise ValueError('Impurity scratch identifier must contain only ASCII letters, digits, underscores or hyphens')
    name, restricted = configuration['impurity_solver'], configuration['reference'] == 'restricted'
    if name not in ('fci', 'ccsd', 'block2_dmrg'):
        raise ValueError('Unsupported native model impurity solver: ' + str(name))
    scratch = Path(scratch_directory).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    arguments = []
    if name == 'block2_dmrg':
        native = _NativeBlock2Bridge(configuration, scratch, fragment_id)
    else:
        from libdmet2.solver.fci_solver import FCI
        from libdmet2.solver.cc_solver import CCSolver
        cls = FCI if name == 'fci' else CCSolver
        beta = get_beta_policy(configuration)['impurity']
        native = cls(restricted=restricted, ghf=False, restart=False,
            newton_ah=name == 'fci' and restricted and math.isinf(beta),
            beta=beta, tol=configuration['solver_tolerance'],
            max_cycle=configuration['solver_max_cycle'], max_memory=configuration['solver_max_memory_mb'],
            stdout=output, verbose=4)
        native.scfsolver.chkfile = str(scratch / (fragment_id+'-scf.h5'))
        native.scfsolver.mol.stdout = output
        arguments = [('scf_max_cycle', configuration['solver_max_cycle'])]
        if name == 'ccsd':
            arguments.append(('fname_cc', str(scratch / (fragment_id+'-cc.h5'))))
    return _AuditedModelSolver(native, solver_name=name, restricted=restricted,
        impurity_scf_diis=configuration['impurity_scf_diis']), arguments


def _max_spin_bath(lattice, density, *, tolerance=1e-9):
    """Keep all fractional environment modes and complete the smaller spin bath.

    Completion follows the existing campaign policy; it does not clip the
    density or discard fractional modes to force an affordable solver size.
    """
    import numpy as np
    from scipy.linalg import eigh
    nlo, ncells = lattice.nlo, lattice.ncells
    impurity = list(lattice.imp_idx)
    if set(lattice.val_idx) != set(impurity):
        raise ValueError('Max spin bath requires an all-valence impurity')
    environment = [i for i in range(nlo * ncells) if i not in impurity]
    full = np.asarray(lattice.expand(density))
    spectra, vectors, selected = [], [], []
    for block in full[:, environment][:, :, environment]:
        if not np.all(np.isfinite(block)) or not np.allclose(block, block.conj().T, atol=1e-10, rtol=0):
            raise ValueError('Environment density must be finite and Hermitian')
        values, coeff = eigh(block)
        if np.any(values < -1e-7) or np.any(values > 1 + 1e-7):
            raise ValueError('Environment natural occupations lie outside [0,1]')
        spectra.append(values)
        vectors.append(coeff)
        selected.append(np.flatnonzero((abs(values) > tolerance) & (abs(1-values) > tolerance)).tolist())
    counts = [len(indices) for indices in selected]
    target = max(counts)
    basis = np.zeros((len(counts), nlo * ncells, len(impurity) + target), dtype=full.dtype)
    additions = []
    for spin, (values, coeff, keep) in enumerate(zip(spectra, vectors, selected)):
        omitted = [i for i in range(len(values)) if i not in keep]
        omitted.sort(key=lambda i: (-min(abs(values[i]), abs(1-values[i])), i))
        added = omitted[:target-len(keep)]
        basis[spin, impurity, :len(impurity)] = np.eye(len(impurity))
        basis[spin, environment, len(impurity):] = coeff[:, keep + added]
        additions.append({'indices': added, 'eigenvalues': values[added].tolist()})
    return basis.reshape(len(counts), ncells, nlo, -1), {
        'policy': 'max', 'original_bath_counts': counts, 'common_bath_count': target,
        'added_environment_orbitals': additions, 'tol_bath': tolerance}


def _audit_basis(basis, lattice):
    import numpy as np
    basis = np.asarray(basis)
    nimp, total = len(lattice.imp_idx), lattice.ncells * lattice.nlo
    if basis.ndim != 4 or basis.shape[0] not in (1, 2) or basis.shape[1:3] != (lattice.ncells, lattice.nlo):
        raise ValueError('Embedding basis has an invalid spin or lattice layout')
    neo = basis.shape[-1]
    if not nimp <= neo <= total or not np.all(np.isfinite(basis)):
        raise ValueError('Embedding basis exceeds its environment or is nonfinite')
    flat = basis.reshape(basis.shape[0], total, neo)
    residual = float(np.max(np.abs(flat.conj().swapaxes(-1, -2) @ flat - np.eye(neo))))
    canonical = np.zeros((total, nimp))
    canonical[lattice.imp_idx, np.arange(nimp)] = 1
    if residual > 1e-7 or not np.allclose(flat[:, :, :nimp], canonical, atol=1e-7, rtol=0):
        raise ValueError('Embedding basis is not orthonormal with canonical impurity columns')
    return {'embedding_orbital_count': neo, 'bath_orbital_count': neo-nimp,
            'orthogonality_max_abs': residual}


def _embedding_sector(projected, *, nimp, fractional_count, spin=0, restricted=False):
    """Retain the campaign's explicitly fixed valence sector for ensembles."""
    evidence = audit_model_density(projected, restricted=restricted, name='projected embedding mean-field density')
    trace = evidence['electron_count']
    if fractional_count:
        number = 2 * nimp
        selection = 'valence_sector_for_fractional_mean_field'
    else:
        number = round(trace)
        if abs(number-trace) > 1e-5:
            raise ValueError('Idempotent projected embedding density has noninteger electron count')
        selection = 'projected_mean_field_density_trace'
    norb = projected.shape[-1]
    if (number+spin) % 2 or min(number+spin, number-spin) < 0 or max(number+spin, number-spin) > 2*norb:
        raise ValueError('Selected embedding spin sector exceeds orbital capacity')
    return int(number), {'selection': selection, 'projected_density_traces': evidence['spin_electron_counts'],
                        'projected_electron_count': trace, 'selected_electron_count': int(number),
                        'selected_spin': int(spin), 'fractional_occupation_count': int(fractional_count),
                        'rounding_tolerance': 1e-5}


def _audit_rdm2(rdm2, rdm1, populations):
    import numpy as np
    neo = rdm1.shape[-1]
    if not np.all(np.isfinite(rdm2)):
        raise ValueError('FCI spin 2RDM has invalid shape or nonfinite entries')
    na, nb = populations
    if rdm2.shape == (1, neo, neo, neo, neo):
        density = rdm1[0] if rdm1.ndim == 3 else rdm1
        differences = [np.einsum('pqrr->pq', rdm2[0])-(na+nb-1)*density]
    elif rdm2.shape == (3, neo, neo, neo, neo):
        differences = [np.einsum('pqrr->pq', rdm2[0])-(na-1)*rdm1[0],
                   np.einsum('pqrr->pq', rdm2[1])-(nb-1)*rdm1[1],
                   np.einsum('pqrr->pq', rdm2[2])-nb*rdm1[0],
                   np.einsum('ppqr->qr', rdm2[2])-na*rdm1[1]]
    else:
        raise ValueError('Correlated spin 2RDM has an invalid shape')
    residual = max(float(np.max(np.abs(value))) for value in differences)
    if residual > 1e-6:
        raise ValueError('Correlated 2RDM contractions disagree with its 1RDM')
    return residual


def _mix_parameters(current, fitted, configuration, iteration, diis):
    import numpy as np
    previous, proposed = np.asarray(current).copy(), np.asarray(fitted).copy()
    raw_change = float(np.linalg.norm(proposed-previous) / previous.size)
    use_diis = configuration['diis_enabled'] and iteration >= configuration['diis_start']
    if use_diis:
        proposed = diis.update(proposed)
    mixing = configuration['correlation_potential_mixing']
    updated = previous + mixing * (proposed-previous)
    if not np.all(np.isfinite(updated)):
        raise ValueError('Outer correlation-potential update is nonfinite')
    return updated, {'correlation_potential_mixing': mixing,
                     'correlation_potential_diis_applied': bool(use_diis),
                     'correlation_potential_fit_change_per_parameter': raw_change,
                     'correlation_potential_change_per_parameter': float(np.linalg.norm(updated-previous)/previous.size),
                     'diis_vectors': int(diis.get_num_vec())}


def _iteration_records(native, *, nimp, fit_records, restricted=False):
    records = []
    for index, row in enumerate(native.iter_history):
        cycle, energy, change, fit, density_change, dvcor = row
        record = {'iteration': int(cycle)+1, 'energy_per_cell': real_scalar(energy, 'DMET energy'),
                  'energy_per_site': real_scalar(energy, 'DMET energy') / nimp,
                  'energy_change': real_scalar(change, 'energy change'),
                  'mean_field_rdm1_change_max_abs': real_scalar(density_change, 'density change') / (2 if restricted else 1),
                  'density_fit_error': native_fit_residual(fit),
                  'density_fit_native_objective': real_scalar(fit, 'fit error'),
                  'correlation_potential_change_max_abs': real_scalar(dvcor, 'vcor change')}
        if index < len(fit_records):
            record.update(fit_records[index])
        records.append(record)
    return records


def run_model_dmet(spec, configuration, *, scratch_directory, reference_density=None,
                   collect_local_rdms=False):
    """Return raw scientific evidence, arrays, a log reference and checkpoints."""
    import numpy as np
    del collect_local_rdms  # FCI local 2RDM evidence is always retained.
    if configuration['execution_mode'] != 'translational':
        from .model_finite_graph import run_finite_graph_dmet
        return run_finite_graph_dmet(spec, configuration, scratch_directory=scratch_directory,
            reference_density=reference_density, collect_local_rdms=True)
    restricted = configuration['reference'] == 'restricted'
    availability = libdmet2_availability()
    if not availability['available']:
        raise RuntimeError(availability['reason'])
    root = Path(scratch_directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='libdmet2-model-', dir=root))
    log_path = attempt / 'log-libdmet2-output.log'
    provider_log = {'provider': 'libdmet2', 'kind': 'dmet_output_log', 'path': str(log_path)}
    stage = 'model_bridge'
    records, mf_records, bath_records, fit_records = [], [], [], []
    solver = None
    adiis = None
    with NATIVE_EXECUTION_LOCK, log_path.open('w', encoding='utf-8') as output, \
            redirect_stdout(output), redirect_stderr(output):
        try:
            from pyscf import lib
            from libdmet2.dmet import rdmet, udmet
            from .model_hamiltonian import build_model_bridge, install_model_hooks, expand_density_to_site

            bridge = build_model_bridge(spec, configuration, scratch_directory=attempt,
                                        reference_density=reference_density)
            mf = bridge['mean_field']
            for lattice in bridge['lattices']:
                lattice.stdout = output
                lattice.cell.stdout = output
                lattice.supercell.stdout = output
            with native_context(attempt, mf, output):
                stage = 'initialization'
                betas = get_beta_policy(configuration)
                solver, solver_args = create_model_impurity_solver(configuration, output=output,
                    scratch_directory=attempt, fragment_id='representative-impurity')
                driver_class = rdmet.RDMET if restricted else udmet.UDMET
                native = driver_class(bridge['lattices'], mf, [solver], None,
                    vcor=bridge['vcor'], rdm1_ao=bridge['initial_density_k'],
                    nelec=bridge.get('native_nelec'), solver_argss=[solver_args],
                    chkfile=str(attempt / 'native-udmet.h5'), diis=False, diis_on_vcor=False,
                    load_mu_history=False, fit_spin=not restricted)
                install_model_hooks(native, bridge, configuration)
                configure_model_occupations(native)
                lattice = bridge['lattices'][0]
                nimp = lattice.nimp
                native.max_cycle = configuration['max_iterations']
                # Native e_tot is the energy of the representative cell. The
                # k-mesh/lattice size must not rescale its stopping threshold.
                native.tol_energy = configuration['energy_tolerance']
                native.tol_rdm1 = configuration['density_tolerance'] * (2 if restricted else 1)
                native.beta = betas['lattice']
                native.fit_max_cycle = 300
                native.ytol, native.gtol = 1e-7, 1e-5
                native.int_bath = configuration['interacting_bath']
                native.charge_self_consistency = bool(configuration['contains_intersite_v'] or native.int_bath)
                native.restart_file = None
                native.mu_solver_args['tol'] = min(1e-4, configuration['density_tolerance'] * .1)
                native.save_ham = True
                adiis = lib.diis.DIIS(filename=str(attempt / 'outer-vcor-diis.h5'))
                adiis.space = configuration['diis_space']
                solve_mf, get_bath, fit_vcor = native.solve_mf, native.get_bath, native.fit_vcor

                def audited_mf(*args, **kwargs):
                    kwargs['fock_lo'] = native.hcore_lo
                    value = physical_mean_field_energy(native, solve_mf(*args, **kwargs))
                    rho = np.asarray(native.rdm1_mf)
                    if restricted and rho.shape == (1, native.nkpts, native.nlo, native.nlo):
                        rho = rho[0]
                    expected = ((native.nkpts, native.nlo, native.nlo) if restricted else
                                (2, native.nkpts, native.nlo, native.nlo))
                    if rho.shape != expected:
                        raise ValueError('Model lattice mean-field density layout is invalid')
                    populations = [native.nelec/2]*2 if restricted else native.nelec
                    evidence = audit_model_density(rho.mean(axis=0 if restricted else 1),
                        restricted=restricted, populations=populations, name='lattice mean-field density')
                    if not np.all(np.isfinite(rho)) or not np.allclose(rho, rho.conj().swapaxes(-1,-2), atol=1e-7):
                        raise ValueError('Lattice mean-field density is nonfinite or non-Hermitian')
                    occupations = np.asarray(native.mo_occ) / (2 if restricted else 1)
                    fractional = int(np.count_nonzero((occupations > 1e-8) & (occupations < 1-1e-8)))
                    fixed_svd = configuration.get('bath_construction', 'native') == 'fixed_svd'
                    native.type_bath = 'svd' if fixed_svd else ('eig' if fractional else 'svd')
                    if fixed_svd:
                        native.nbath = min(nimp, lattice.ncells * lattice.nlo - nimp)
                    native.nelec_embs_given = 'val' if fractional else None
                    native.spin_embs_given = [configuration['libdmet_sz']] if fractional else None
                    evidence.update(iteration=int(native.cycle)+1, energy=real_scalar(native.e_mf, 'model MF energy'),
                                    fractional_occupation_count=fractional, kind=native.type_bath,
                                    chemical_potential=copy.deepcopy(native._model_lattice_mu))
                    mf_records.append(evidence)
                    return value

                def audited_bath(imp_id, *args, **kwargs):
                    if configuration.get('bath_construction', 'native') == 'fixed_svd':
                        basis = get_bath(imp_id, *args, **kwargs)
                        evidence = {'policy': 'fixed_svd', 'kind': native.type_bath,
                                    'requested_bath_count': int(native.nbath)}
                    elif native.type_bath == 'eig' and configuration['bath_spin_dimension_policy'] == 'max' and not native.int_bath:
                        density = np.asarray(native.rdm1_mf_R)
                        if restricted:
                            density = density.reshape(1, lattice.ncells, lattice.nlo, lattice.nlo) * .5
                        basis, evidence = _max_spin_bath(lattice, density)
                    else:
                        if lattice.ncells == 1:
                            native.nbath = 0
                        basis = get_bath(imp_id, *args, **kwargs)
                        evidence = {'policy': 'native', 'kind': native.type_bath}
                    evidence.update(_audit_basis(basis, lattice))
                    if evidence['policy'] == 'fixed_svd' and evidence['bath_orbital_count'] != native.nbath:
                        raise ValueError('Native SVD bath dimension differs from the requested fixed size')
                    projected = native.trans_rdm1(native.rdm1_mf, lattice.R2k(basis))
                    number, sector = _embedding_sector(projected, nimp=nimp,
                        fractional_count=mf_records[-1]['fractional_occupation_count'],
                        spin=configuration['libdmet_sz'], restricted=restricted)
                    native.nelec_embs_given = [number]
                    native.spin_embs_given = [configuration['libdmet_sz']]
                    evidence['electron_count_selection'] = sector
                    evidence.update(iteration=int(native.cycle)+1, kind=native.type_bath)
                    bath_records.append(evidence)
                    return basis

                def mixed_fit(*args, **kwargs):
                    before = np.array(native.vcor.param, copy=True)
                    before_mat = np.array(native.vcor.get(), copy=True)
                    original_fock = native.fock_lo
                    original_beta = native.beta
                    native.fock_lo = np.broadcast_to(native.hcore_lo, original_fock.shape).copy()
                    native.beta = betas['fit']
                    native.fit_kwargs['num_grad'] = math.isinf(betas['fit'])
                    candidate = copy.copy(native.vcor)
                    candidate.update(before.copy())
                    kwargs['vcor'] = candidate
                    try:
                        fitted, begin, end = fit_vcor(*args, **kwargs)
                    finally:
                        native.fock_lo = original_fock
                        native.beta = original_beta
                    if native.cycle >= configuration['trace_fix_start']:
                        matrix = np.array(fitted.get(), copy=True)
                        shift = np.diagonal(matrix-before_mat, axis1=-2, axis2=-1).mean()
                        matrix -= shift * np.eye(native.nlo)
                        fitted.assign(matrix)
                    parameters, evidence = _mix_parameters(before, fitted.param, configuration, native.cycle, adiis)
                    fitted.update(parameters)
                    evidence.update(iteration=int(native.cycle)+1, density_fit_error_begin=native_fit_residual(begin),
                                    density_fit_error=native_fit_residual(end),
                                    density_fit_native_objective_begin=real_scalar(begin, 'fit error'),
                                    density_fit_native_objective=real_scalar(end, 'fit error'))
                    fit_records.append(evidence)
                    return fitted, begin, end

                native.solve_mf, native.get_bath, native.fit_vcor = audited_mf, audited_bath, mixed_fit
                # Capture the evaluated mean-field density before the native
                # kernel's final extra solve, which exists only for restart.
                collect_results = native.collect_results
                evaluated = {}

                def collect_evidence(*args, **kwargs):
                    value = collect_results(*args, **kwargs)
                    evaluated['density_R'] = np.array(native.rdm1_mf_R, copy=True)
                    evaluated['density_k'] = np.array(native.rdm1_mf, copy=True)
                    evaluated['mf_energy'] = real_scalar(native.e_mf, 'mean-field energy')
                    evaluated['chemical_potential'] = copy.deepcopy(native._model_lattice_mu)
                    return value

                native.collect_results = collect_evidence
                print_history = native.print_iter_history

                def retain_history():
                    records[:] = _iteration_records(native, nimp=nimp, fit_records=fit_records, restricted=restricted)
                    return print_history()

                native.print_iter_history = retain_history
                stage = 'native_model_dmet'
                native.kernel()
                stage = 'scientific_validation'
                records[:] = _iteration_records(native, nimp=nimp, fit_records=fit_records, restricted=restricted)
                energy = real_scalar(native.e_tot, 'DMET energy per impurity cell')
                rho_emb = np.asarray(native.rdm1_embs[0])
                rho_imp, populations = native.get_rdm1_nelec_imp(lattice, rho_emb, native.C_lo_eos[0])
                population_evidence = audit_model_density(rho_imp, restricted=restricted, name='physical fragment density')
                particle_error = float(np.max(np.abs(np.asarray(populations)-np.asarray(native.nelec))))
                density_global = np.asarray(native.rdm1_glob)
                audit_model_density(density_global[:, 0], restricted=restricted, name='assembled correlated cell density')
                if not np.all(np.isfinite(density_global)):
                    raise ValueError('Assembled correlated lattice density is nonfinite')
                if not solver.energy_evaluations:
                    raise ValueError('Physical DMET energy was not evaluated with the correlated solver')
                reconstruction = real_scalar(native.h0, 'constant energy') + solver.energy_evaluations[-1]['energy']
                energy_error = abs(reconstruction-energy)
                final = records[-1] if records else {}
                checks = [
                    {'id': 'dmet_energy_change', 'category': 'convergence', 'observed': final.get('energy_change'),
                     'operator': 'absolute_less_than', 'limit': configuration['energy_tolerance']},
                    {'id': 'dmet_mean_field_density_change', 'category': 'convergence',
                     'observed': final.get('mean_field_rdm1_change_max_abs'), 'operator': 'less_than',
                     'limit': configuration['density_tolerance']},
                    {'id': 'dmet_all_impurity_calls_converged', 'category': 'convergence',
                     'observed': bool(solver.calls) and all(item['converged'] for item in solver.calls),
                     'operator': 'equal', 'expected': True},
                    {'id': 'dmet_spin_particle_error', 'category': 'constraint', 'observed': particle_error,
                     'operator': 'less_than', 'limit': native.mu_solver_args['tol']},
                    {'id': 'dmet_physical_energy_reconstruction', 'category': 'constraint', 'observed': energy_error,
                     'operator': 'less_than', 'limit': 1e-8},
                    {'id': 'dmet_embedding_basis_orthogonality', 'category': 'constraint',
                     'observed': max((item['orthogonality_max_abs'] for item in bath_records), default=1.0),
                     'operator': 'less_than', 'limit': 1e-7},
                    {'id': 'dmet_lattice_mean_field_valid', 'category': 'constraint',
                     'observed': bool(records) and len(mf_records) >= len(records),
                     'operator': 'equal', 'expected': True},
                ]
                for check in checks:
                    check.update(required=True, source='libdmet2_native_model_adapter')
                converged = bool(records and abs(final['energy_change']) < configuration['energy_tolerance']
                    and final['mean_field_rdm1_change_max_abs'] < configuration['density_tolerance']
                    and particle_error < native.mu_solver_args['tol'] and energy_error < 1e-8
                    and all(item['converged'] for item in solver.calls))
                rdm2 = solver.make_spin_rdm2()
                neo = rho_emb.shape[-1]
                final_call = solver.calls[-1]
                sector = ((final_call['nelec']+final_call['spin'])/2, (final_call['nelec']-final_call['spin'])/2)
                rdm2_residual = _audit_rdm2(rdm2, rho_emb, sector)
                checks.append({'id': 'dmet_spin_rdm2_contractions', 'category': 'constraint',
                    'observed': rdm2_residual, 'operator': 'less_than', 'limit': 1e-6,
                    'required': True, 'source': 'libdmet2_native_model_adapter'})
                mean_field_site = expand_density_to_site(bridge, evaluated['density_R'])
                if restricted:
                    mean_field_site = np.repeat(mean_field_site, 2, axis=0)
                # Native kernel saves the evaluated Hamiltonian before its
                # chemical-potential shift. Its final extra mean-field solve
                # must not be used to reconstruct these diagnostic integrals.
                from libdmet2.system.integral import load as load_integral
                from libdmet2.solver.ao2mo import restore_ham
                evaluated_ham = restore_ham(load_integral(str(attempt / 'ham_imp_0.h5')), 1, in_place=False)
                arrays = {
                    'embedding_basis': np.asarray(native.C_lo_eos[0]),
                    'embedding_density_matrix': rho_emb[None]*.5 if restricted else rho_emb,
                    'fragment_density_matrix': rho_imp[None]*.5 if restricted else rho_imp,
                    'fragment_spin_rdm2': rdm2[:, :nimp, :nimp, :nimp, :nimp],
                    'global_embedding_density_matrix': density_global*.5 if restricted else density_global,
                    'global_embedding_density_matrix_full': expand_density_to_site(bridge, density_global),
                    'mean_field_density_matrix': mean_field_site,
                    'mean_field_density_R': evaluated['density_R'], 'mean_field_density_k': evaluated['density_k'],
                    'reference_density_seed': bridge['initial_density_k'],
                    'mean_field_baseline_potential': bridge['baseline_potential'],
                    'initial_correlation_potential': bridge['initial_correction'],
                    'correlation_potential': np.asarray(native.vcor.get())-bridge['baseline_potential'],
                    'effective_local_potential': np.asarray(native.vcor.get()),
                    'impurity_h1_cd': np.asarray(evaluated_ham.h1)[None] if restricted else np.asarray(evaluated_ham.h1),
                    'impurity_h2_ccdd': np.asarray(evaluated_ham.h2)[None] if restricted else np.asarray(evaluated_ham.h2),
                }
                raw = {'provider': 'libdmet2', 'correlation_initialization': bridge['correlation_initialization'],
                    'native_driver': 'libdmet2.dmet.'+('rdmet.RDMET' if restricted else 'udmet.UDMET')+'.kernel',
                    'converged': converged, 'energy_per_site': energy/nimp, 'energy_per_cell': energy,
                    'mean_field_energy_per_site': evaluated['mf_energy']/nimp,
                    'mean_field_energy_convention': 'physical_hartree_fock_energy_at_auxiliary_lattice_density',
                    'iteration_records': records, 'scientific_checks': checks,
                    'impurity_calls': solver.calls, 'energy_evaluations': solver.energy_evaluations,
                    'fragment_electron_count': population_evidence['electron_count'],
                    'fragment_spin_populations': population_evidence['spin_electron_counts'],
                    'particle_error': particle_error, 'energy_reconstruction_error': energy_error,
                    'bath_evidence': bath_records, 'mean_field_evidence': mf_records[:len(records)],
                    'bath': {'interacting_bath': native.int_bath, 'spin_dimension_policy': configuration['bath_spin_dimension_policy'],
                             'construction': configuration.get('bath_construction', 'native'),
                             'basis_policy': ('fixed_size_svd' if configuration.get('bath_construction') == 'fixed_svd'
                                              else 'eig_for_fractional_mean_field_occupations_otherwise_svd'),
                             'basis_shape': list(np.asarray(native.C_lo_eos[0]).shape),
                             'embedding_orbital_count': neo, 'spin_dimension_diagnostics': bath_records[-1],
                             'noninteracting_v_convention': bridge['metadata'].get('noninteracting_v_convention')},
                    'metadata': bridge['metadata'], 'provider_availability': availability,
                    'reference_density_initialization': bridge.get('initialization', {}),
                    'hamiltonian_evidence': bridge.get('hamiltonian_audit', []),
                    'numerical_array_metadata': {
                        'impurity_h1_cd': {'iteration': len(records), 'source': 'native.ham_imp_0.h5',
                            'chemical_potential_shift': 'not_applied', 'spin_order': 'restricted' if restricted else 'alpha_beta'},
                        'impurity_h2_ccdd': {'iteration': len(records), 'source': 'native.ham_imp_0.h5',
                            'symmetry': 1, 'spin_order': 'spin_independent' if restricted else 'aa_bb_ab'},
                    },
                    'rdm2_contraction_residual': rdm2_residual,
                    'chemical_potential': evaluated['chemical_potential'],
                    'impurity_chemical_potential_shift': np.asarray(native.mu_glob).tolist(),
                    'chemical_potential_convention': {'chemical_potential': 'evaluated_lattice_fermi_level',
                        'impurity_chemical_potential_shift': 'native_mu_glob_subtracted_on_impurity',
                        'null_lattice_fermi_level': 'empty_or_full_sector_infinite_limit'},
                    'correlation_potential_fit': {'implementation': 'native_libdmet2_fit_vcor_full',
                        'beta': None if math.isinf(betas['fit']) else betas['fit'],
                        'max_iterations': 300, 'method': 'BFGS', 'num_grad': math.isinf(betas['fit']),
                        'objective': 'spin_weighted_squared_density_residual',
                        'reported_residual': 'sqrt_native_objective_divided_by_two',
                        'scope': 'representative_cell_local_density'},
                    'energy_convergence_measure': 'energy_per_cell',
                    'density_fit_error_is_diagnostic_only': True}
                (attempt / 'scientific-evidence.json').write_text(json.dumps(raw, indent=2, allow_nan=False)+'\n')
                return raw, arrays, provider_log, checkpoint_files(attempt, kind='dmet_checkpoint')
        except Exception as exc:
            traceback.print_exc(file=output)
            evidence = {'stage': stage, 'error': str(exc), 'iteration_records': records,
                        'mean_field_evidence': mf_records, 'bath_evidence': bath_records,
                        'impurity_calls': solver.calls if solver is not None else []}
            (attempt / 'failure-evidence.json').write_text(json.dumps(evidence, indent=2, allow_nan=False)+'\n')
            raise LibDMET2ExecutionError(str(exc), provider_log=provider_log,
                provider_files=checkpoint_files(attempt, kind='dmet_checkpoint'), stage=stage) from exc
        finally:
            # The outer DIIS belongs to this adapter, so native.kernel does not
            # close its checkpoint. Flush it before the caller stages artifacts.
            handle = getattr(adiis, '_diisfile', None)
            if handle is not None:
                handle.close()
                adiis._diisfile = None
