"""Task input vocabulary and the TaskSpec field each shorthand addresses.

A None target marks an ordinary top-level field. An alias matching its target
section applies only to scalar inputs. When multiple flat spellings occur in
a legacy request the last registered spelling takes precedence.
"""
from __future__ import annotations


# Reuse the same spellings when a capability is offered in multiple domains.
HF_ALIASES = ('hartree-fock', 'hartree fock', 'hartreefock')
DFT_ALIASES = ('ks-dft', 'kohn-sham', 'kohn sham')
CCSD_T_ALIASES = ('ccsd(t)', 'ccsd-t')
FCI_ALIASES = ('full ci', 'full-ci', 'fullci')
BLOCK2_ALIASES = ('block2', 'block2-dmrg', 'dmrg')


_TASK_INPUT_PATHS = {
    'density_fit': 'density_fitting.enabled',
    'df': 'density_fitting.enabled',
    'auxbasis': 'density_fitting.auxbasis',
    'df_auxbasis': 'density_fitting.auxbasis',
    'density_fitting_auxbasis': 'density_fitting.auxbasis',
    'active_orbitals': 'active_space.orbital_indices',
    'active_space': 'active_space.enabled',
    'active_space_approved': 'active_space.approved',
    'active_space_method': 'active_space.selection_method',
    'analysis': None,
    'atom': 'system.atom',
    'avas_minimal_basis': 'active_space.avas_minimal_basis',
    'avas_targets': 'active_space.avas_targets',
    'avas_threshold': 'active_space.avas_threshold',
    'basis': 'system.basis',
    'charge': 'system.charge',
    'conv_tol': 'runtime.conv_tol',
    'conv_tol_grad': 'runtime.conv_tol_grad',
    'density_fitting': 'density_fitting.enabled',
    'diis_space': 'runtime.diis_space',
    'dimension': 'periodic.dimension',
    'embedding': None,
    'energy_window': 'active_space.energy_window',
    'grid_level': 'runtime.grid_level',
    'initial_state': None,
    'job': 'job.name',
    'kmesh': 'periodic.kmesh',
    'kpoint_scheme': 'periodic.kpoint_scheme',
    'kpoint_shift': 'periodic.kpoint_shift',
    'localization_method': 'orbital_processing.localization_method',
    'max_cycle': 'runtime.max_cycle',
    'message': None,
    'method': 'method.name',
    'model_hamiltonian': None,
    'model_hamiltonian_input_file': 'model_hamiltonian.input_file',
    'molecular_dynamics': None,
    'ncas': 'active_space.ncas',
    'nelecas': 'active_space.nelecas',
    'occupation_window': 'active_space.occupation_window',
    'orbital_indices': 'active_space.orbital_indices',
    'orbital_processing': 'orbital_processing.enabled',
    'outputs': 'analysis.outputs',
    'periodic': None,
    'periodic_band_path': 'periodic.band_path',
    'periodic_band_path_mode': 'periodic.band_path_mode',
    'periodic_band_path_npoints': 'periodic.band_path_npoints',
    'periodic_band_path_reference_distance': 'periodic.band_path_reference_distance',
    'periodic_band_path_special_points': 'periodic.band_path_special_points',
    'periodic_band_path_symprec': 'periodic.band_path_symprec',
    'periodic_basis': 'periodic.basis',
    'periodic_density_fitting_auxbasis': 'periodic.density_fitting_auxbasis',
    'periodic_density_fitting_method': 'periodic.density_fitting_method',
    'periodic_exxdiv': 'periodic.exxdiv',
    'periodic_fft_mesh': 'periodic.fft_mesh',
    'periodic_ke_cutoff': 'periodic.ke_cutoff',
    'periodic_precision': 'periodic.precision',
    'periodic_pseudo': 'periodic.pseudo',
    'periodic_smearing_fix_spin': 'periodic.smearing_fix_spin',
    'periodic_smearing_method': 'periodic.smearing_method',
    'periodic_smearing_sigma': 'periodic.smearing_sigma',
    'periodic_structure_format': 'periodic.structure_format',
    'periodic_structure_text': 'periodic.structure_text',
    'post_cas': None,
    'prompt': None,
    'quality_gates': None,
    'request': None,
    'request_summary': None,
    'restricted': 'method.restricted',
    'runtime': None,
    'sc_nevpt2': 'post_cas.sc_nevpt2.enabled',
    'sc_nevpt2_density_fit': 'post_cas.sc_nevpt2.density_fit',
    'sc_nevpt2_root': 'post_cas.sc_nevpt2.root',
    'scf_algorithm': 'runtime.scf_algorithm',
    'schema': None,
    'selection_method': 'active_space.selection_method',
    'solver': 'solver.name',
    'spin': 'system.spin',
    'symmetry': 'system.symmetry',
    'system': None,
    'task_type': None,
    'unit': 'system.unit',
    'use_natural_orbitals': 'orbital_processing.use_natural_orbitals',
    'verbose': 'runtime.verbose',
    'workflow': None,
    'xc': 'method.xc',
}

# The diagnostic target and executing solver coincide only at a CAS stage.
# The flat spellings are accepted at input, never advertised as additional knobs.
CAS_SOLVER_FIELDS = (
    ('solver', 'name', 'options'),
    ('', 'active_space_solver', 'active_space_solver_options'),
    ('active_space', 'target_solver', 'target_solver_options'),
)
CAS_SOLVER_SHORTHAND = tuple(key for section, *keys in CAS_SOLVER_FIELDS if not section for key in keys)
TASK_INPUT_FIELDS = (*_TASK_INPUT_PATHS, *CAS_SOLVER_SHORTHAND)

# Geometry spellings are accepted only when importing Study inputs.
_STUDY_INPUT_PATHS = {'geometry': 'system.atom', 'coordinates': 'system.atom'}

# A complete set of scalar aliases can replace the section in planner drafts.
# Keep richer structures intact so options with no shorthand remain expressible.
_FLAT_SECTIONS = {'system', 'method', 'job', 'runtime', 'analysis', 'post_cas'}
_REQUEST_FIELDS = {'message', 'prompt', 'request', 'request_summary', 'schema'}


def build_task_input_families(item_factory):
    preferred = {}
    field_aliases = {}
    scalar_aliases = {}
    for name, path in _TASK_INPUT_PATHS.items():
        if path is None:
            if name not in _FLAT_SECTIONS and name not in _REQUEST_FIELDS:
                preferred[name] = name
            continue
        preferred.setdefault(path, name if path.partition('.')[0] in _FLAT_SECTIONS else path)
        if name == path.rpartition('.')[0]:
            scalar_aliases[name] = path
        else:
            field_aliases.setdefault(path, []).append(name)
    return {'task_inputs': [item_factory(
        'shorthand', 'Task shorthand input contract', 'task.input',
        description='Accepted task input fields, normalized into the canonical TaskSpec.',
        metadata={
            'fields': list(TASK_INPUT_FIELDS),
            'field_aliases': field_aliases,
            'scalar_aliases': scalar_aliases,
            'study_aliases': _STUDY_INPUT_PATHS,
            'preferred_names': preferred,
            'canonical_schema': 'pyscf-agent.task-spec.v1',
            'unknown_fields': 'reject',
        },
    )]}
