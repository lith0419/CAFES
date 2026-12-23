"""Reviewable periodic IAO/PAO preparation for the native libDMET2 driver."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

from ...backend.artifacts import write_json_artifact
from ...contracts import task_spec_to_dict
from ...serialization import canonical_json, same_json
from ...embedding.artifacts import read_embedding_hdf5
from ...embedding.contracts import approve_correlated_subspace_audit
from ...embedding.preparation import prepare_embedding_artifacts
from ...embedding.transforms import transform_density_to_local
from .availability import libdmet2_availability
from .contracts import validate_periodic_dmet_request
from .fragments import normalize_periodic_fragments, strict_orbital_indices


def kpoint_reference(mean_field: Any) -> Any:
    """Give the native driver a real KRHF object even for a Gamma calculation."""
    # Gamma RHF also exposes .kpts; its orbital arrays still lack the k axis.
    # PySCF's converter is a no-op for KRHF and preserves converged RHF data.
    mean_field = mean_field.to_kscf()
    if not bool(mean_field.converged):
        raise ValueError('libDMET2 requires a converged periodic HF reference')
    return mean_field


def _reference_request(task_spec: Any) -> dict:
    """The inputs that define the reference and its localized basis."""
    payload = task_spec_to_dict(task_spec)
    identity = {key: payload[key] for key in ('system', 'method', 'periodic')}
    identity['localization'] = {
        key: payload['embedding'][key]
        for key in ('localization_method', 'minimal_basis', 'include_pao')
    }
    # Provenance must compare equal after it is read back from a file.
    return json.loads(canonical_json(identity))


def _artifact_path(reference: Mapping[str, Any], kind: str) -> Path:
    if not isinstance(reference, Mapping) or reference.get('kind') != kind:
        raise ValueError('libDMET2 requires a registered {0} artifact'.format(kind))
    path = Path(str(reference.get('path') or '')).expanduser()
    if not path.is_file():
        raise ValueError('libDMET2 {0} artifact is missing: {1}'.format(kind, path))
    return path


def _fragments(task_spec: Any, nlo: int, orbital_partition: Any = None) -> list:
    selected = strict_orbital_indices(task_spec.embedding.correlated_orbital_indices)
    if selected and sorted(selected) != list(range(nlo)):
        raise ValueError('Periodic libDMET2 currently requires the complete IAO/PAO space')
    if task_spec.embedding.correlated_atom_indices:
        raise ValueError('Periodic libDMET2 fragments must use explicit localized orbital_indices')
    return normalize_periodic_fragments(
        task_spec.embedding.fragments, norb=nlo, orbital_partition=orbital_partition,
    )


def _check_basis(coefficients: Any, overlap: Any) -> None:
    import numpy as np

    if coefficients.ndim != 3 or coefficients.shape != overlap.shape:
        raise ValueError('libDMET2 requires a complete k-point/AO/local-orbital coefficient array')
    if not np.all(np.isfinite(coefficients)):
        raise ValueError('Localized coefficients must be finite')
    gram = coefficients.conj().swapaxes(-1, -2) @ overlap @ coefficients
    if not np.allclose(gram, np.eye(coefficients.shape[-1]), atol=1e-7, rtol=0):
        raise ValueError('Localized orbitals do not satisfy C† S C = I')


def prepare_periodic_dmet_subspace_artifacts(state: dict, task_spec: Any, context: Mapping[str, Any]) -> dict:
    import numpy as np
    from libdmet2.lo import make_lo
    from libdmet2.system import lattice

    validated = validate_periodic_dmet_request(task_spec)
    mean_field = kpoint_reference(context['mean_field'])
    native_lattice = lattice.Lattice(mean_field.cell, task_spec.periodic.kmesh)
    if not np.allclose(native_lattice.kpts, mean_field.kpts, atol=1e-9, rtol=0):
        raise ValueError('libDMET2 and the periodic reference use different k-point conventions')
    coefficients, core, valence, virtual = make_lo.get_iao(
        mean_field, minao=task_spec.embedding.minimal_basis,
        occ_smearing=False, full_return=True,
    )
    coefficients = np.asarray(coefficients)
    overlap = np.asarray(mean_field.get_ovlp())
    _check_basis(coefficients, overlap)
    if len(core):
        raise ValueError('Frozen-core libDMET2 is not supported by this adapter')
    partition = {'core': [], 'valence': [int(i) for i in valence], 'virtual': [int(i) for i in virtual]}
    if sorted(partition['valence'] + partition['virtual']) != list(range(coefficients.shape[-1])):
        raise ValueError('IAO/PAO orbital partition does not cover the localized basis')
    fragments = _fragments(task_spec, coefficients.shape[-1], partition)
    density = np.asarray(mean_field.make_rdm1())
    local_density = transform_density_to_local(density, coefficients, overlap, layout='kpoint')
    occupations = np.diagonal(local_density, axis1=-2, axis2=-1).real.mean(axis=0)
    if not np.isclose(occupations.sum(), mean_field.cell.nelectron, atol=1e-6, rtol=0):
        raise ValueError('IAO/PAO preparation did not preserve the cell electron count')
    labels = [str(label) for label in mean_field.cell.ao_labels()]
    provenance = {
        'schema': 'pyscf-agent.libdmet2-preparation.v1',
        'reference_request': _reference_request(task_spec),
        'provider_version': libdmet2_availability().get('version'),
        'orbital_partition': partition,
        'fragment_policy': 'disjoint_complete_unit_cell',
        'kpoints': np.asarray(mean_field.kpts).tolist(),
        'eri_source': 'periodic_ao_density_fitting_rebuilt_from_verified_reference',
        'energy_unit': 'hartree',
        'energy_normalization': 'per_unit_cell',
    }
    prepared = prepare_embedding_artifacts(
        state, system_type='periodic', provider='libdmet2',
        one_body=mean_field.get_hcore(), fock=mean_field.get_fock(),
        density=density, overlap=overlap, coefficients=coefficients,
        correlated_orbital_indices=list(range(coefficients.shape[-1])),
        localization_method='iao_pao', matrix_layout='kpoint',
        orbital_labels=labels, occupations=occupations.tolist(), fragments=fragments,
        selection_reasons=['Complete IAO/PAO basis, partitioned into disjoint unit-cell fragments; no frozen core.'],
        electron_count={'periodic_cell': int(mean_field.cell.nelectron), 'localized_space': float(occupations.sum())},
        provenance=provenance,
    )
    patch = prepared['task_spec_patch']['embedding']
    patch['minimal_basis'] = task_spec.embedding.minimal_basis
    patch['include_pao'] = True
    for field, kind in (
        ('reference_artifact', 'embedding_reference'),
        ('localized_subspace_artifact', 'localized_subspace'),
        ('localized_hamiltonian_artifact', 'localized_hamiltonian'),
    ):
        prepared['audit']['artifacts'][kind] = copy.deepcopy(patch[field])
    prepared['audit']['provenance'] = provenance
    prepared['audit']['fragment_partition'] = {
        'policy': 'disjoint_complete_unit_cell',
        'fragment_count': len(fragments),
        'fragments': [{
            **fragment,
            'valence_orbital_indices': [i for i in fragment['orbital_indices'] if i in partition['valence']],
            'virtual_orbital_indices': [i for i in fragment['orbital_indices'] if i in partition['virtual']],
            'reference_population': float(occupations[fragment['orbital_indices']].sum()),
        } for fragment in fragments],
    }
    audit_ref = write_json_artifact(state, 'correlated_subspace_audit', 'correlated-subspace-audit.json', prepared['audit'])
    patch['audit_artifact'] = audit_ref
    prepared['task_spec_patch']['solver'] = {'name': 'dmet', 'options': validated['options']}
    prepared['localized_orbital_count'] = coefficients.shape[-1]
    prepared['orbital_partition'] = partition
    return prepared


def load_approved_periodic_dmet_subspace(state: dict, task_spec: Any, context: Mapping[str, Any]) -> dict:
    import numpy as np

    if not task_spec.embedding.approved:
        raise ValueError('The libDMET2 correlated subspace must be approved before execution')
    mean_field = kpoint_reference(context['mean_field'])
    audit_path = _artifact_path(task_spec.embedding.audit_artifact, 'correlated_subspace_audit')
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    provenance = audit.get('provenance') or {}
    # Audits made before 0.3.1 lack the request; the HF matrices are compared below.
    if audit.get('provider') != 'libdmet2' or not same_json(
        provenance.get('reference_request', _reference_request(task_spec)), _reference_request(task_spec),
    ):
        raise ValueError('The approved libDMET2 subspace belongs to a different reference or localization request')
    loaded = {}
    for field, kind in (
        ('reference_artifact', 'embedding_reference'),
        ('localized_subspace_artifact', 'localized_subspace'),
        ('localized_hamiltonian_artifact', 'localized_hamiltonian'),
    ):
        loaded[kind] = read_embedding_hdf5(_artifact_path(getattr(task_spec.embedding, field), kind))
        if loaded[kind]['metadata'].get('provenance') != provenance:
            raise ValueError('Embedding artifacts have inconsistent libDMET2 provenance')
    reference = loaded['embedding_reference']['datasets']
    overlap = np.asarray(mean_field.get_ovlp())
    for name, values in (('overlap', overlap), ('one_body', mean_field.get_hcore()), ('density', mean_field.make_rdm1())):
        values = np.asarray(values)
        original = np.asarray(reference[name])
        if values.shape != original.shape or not np.allclose(values, original, atol=1e-6, rtol=0):
            raise ValueError('The current HF {0} differs from the approved reference'.format(name))
    coefficients = loaded['localized_subspace']['datasets']['coefficients_ao_lo']
    _check_basis(coefficients, overlap)
    fragments = _fragments(task_spec, coefficients.shape[-1], provenance['orbital_partition'])
    if fragments != [{key: f[key] for key in ('fragment_id', 'label', 'orbital_indices')} for f in audit['fragments']]:
        raise ValueError('The libDMET2 fragments changed after subspace preparation')
    if audit.get('orbital_indices') != list(range(coefficients.shape[-1])):
        raise ValueError('The audited localized space is incomplete')
    if not (audit.get('approval') or {}).get('approved'):
        audit = approve_correlated_subspace_audit(audit, approved_by='user', note='Approved through the calculation review workflow.')
        ref = write_json_artifact(state, 'correlated_subspace_audit', 'correlated-subspace-audit-approved.json', audit)
        task_spec.embedding.audit_artifact = ref
    return {
        'mean_field': mean_field, 'coefficients': coefficients, 'fragments': fragments,
        'orbital_partition': provenance['orbital_partition'],
    }
