from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ...input_validation import boolean, finite_float, finite_float_list, integer, integer_list
from ...model_input import default_model_solver, normalize_model_representation
from ...registry import default_registry
from ...registry.platform import SUPPORTED_MODEL_HAMILTONIANS, SUPPORTED_MODEL_SOLVERS


MODEL_HAMILTONIAN_SCHEMA = 'pyscf-agent.model-hamiltonian.v1'
MODEL_HAMILTONIAN_REPRESENTATIONS = ('finite_cluster', 'bloch')
MAX_BLOCH_KPOINTS = 50_000
MAX_BLOCH_PATH_VERTICES = 64
MAX_BLOCH_PATH_POINTS = 20_000
MAX_BLOCH_DOS_POINTS = 4_001
MAX_BLOCH_DOS_WORK_ITEMS = 200_000_000


def model_spec_graph_view(spec: Dict[str, Any]) -> Dict[str, Any]:
    sites = spec.get('sites') if isinstance(spec.get('sites'), list) else []
    bonds = spec.get('bonds') if isinstance(spec.get('bonds'), list) else []
    nodes = []
    for site in sites:
        if not isinstance(site, dict) or 'id' not in site:
            continue
        nodes.append({
            'id': site.get('id'),
            'x': site.get('x'),
            'y': site.get('y'),
            'sublattice': site.get('sublattice'),
            'cell_index': copy.deepcopy(site.get('cell_index')),
            'basis_index': site.get('basis_index'),
        })
    edges = []
    for bond in bonds:
        if not isinstance(bond, dict) or 'id' not in bond:
            continue
        source = bond.get('source')
        target = bond.get('target')
        edges.append({
            'id': bond.get('id'),
            'source': source,
            'target': target,
            'endpoints': [source, target],
            'periodic': bool(bond.get('periodic')),
            'offset': bond.get('offset') if isinstance(bond.get('offset'), dict) else {'x': 0, 'y': 0},
            'cell_offset': bond.get('cell_offset') if isinstance(bond.get('cell_offset'), list) else None,
            'add_hermitian_conjugate': add_reverse_hopping(bond),
            'kind': bond.get('kind') or 'custom',
        })
    return {
        'representation': 'site-bond graph',
        'node_id_field': 'id',
        'edge_id_field': 'id',
        'edge_endpoint_fields': ['source', 'target'],
        'nodes': nodes,
        'edges': edges,
    }


def ensure_model_spec_graph(spec: Dict[str, Any]) -> Dict[str, Any]:
    graph = spec.get('graph')
    if not isinstance(graph, dict) or not isinstance(graph.get('edges'), list) or not isinstance(graph.get('nodes'), list):
        spec['graph'] = model_spec_graph_view(spec)
    return spec


def _extract_balanced_object(text: str, start: int) -> str:
    depth = 0
    in_string = ''
    escape = False
    object_start = -1
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == '\\':
                escape = True
            elif char == in_string:
                in_string = ''
            continue
        if char in ('"', "'"):
            in_string = char
            continue
        if char == '{':
            if depth == 0:
                object_start = index
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0 and object_start >= 0:
                return text[object_start:index + 1]
    raise ValueError('Unable to find a complete model_spec object')


def parse_model_spec_from_python_input(text: str) -> Dict[str, Any]:
    marker = 'model_spec'
    try:
        module = ast.parse(text)
    except SyntaxError:
        module = None
    if module is not None:
        for node in module.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(target, ast.Name) and target.id == marker for target in node.targets):
                continue
            value = node.value
            if isinstance(value, ast.Call) and value.args:
                function_name = ''
                if isinstance(value.func, ast.Attribute):
                    function_name = value.func.attr
                elif isinstance(value.func, ast.Name):
                    function_name = value.func.id
                first_arg = value.args[0]
                if function_name == 'loads' and isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                    spec = json.loads(first_arg.value)
                    if not isinstance(spec, dict):
                        raise ValueError('model_spec must be a JSON/Python object')
                    return spec
            try:
                spec = ast.literal_eval(value)
            except (TypeError, ValueError):
                break
            if not isinstance(spec, dict):
                raise ValueError('model_spec must be a JSON/Python object')
            return spec

    marker_index = text.find(marker)
    if marker_index < 0:
        raise ValueError('The input file does not contain a model_spec assignment')
    equals_index = text.find('=', marker_index + len(marker))
    if equals_index < 0:
        raise ValueError('The model_spec assignment is incomplete')
    object_text = _extract_balanced_object(text, equals_index + 1)
    try:
        spec = json.loads(object_text)
    except json.JSONDecodeError:
        spec = ast.literal_eval(object_text)
    if not isinstance(spec, dict):
        raise ValueError('model_spec must be a JSON/Python object')
    return spec


def load_model_spec_from_file(path_value: str) -> Dict[str, Any]:
    path = Path(path_value).expanduser()
    if not path.exists():
        raise FileNotFoundError('Model Hamiltonian input file does not exist: {0}'.format(path))
    if not path.is_file():
        raise ValueError('Model Hamiltonian input path is not a file: {0}'.format(path))
    text = path.read_text(encoding='utf-8')
    if path.suffix.lower() == '.json':
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError('Model Hamiltonian JSON file must contain an object')
        return payload
    return parse_model_spec_from_python_input(text)


SITE_FIELD_TYPES = {
    'id': integer, 'x': finite_float, 'y': finite_float, 'epsilon': finite_float, 'U': finite_float,
}
BOND_FIELD_TYPES = {
    'id': integer, 'source': integer, 'target': integer,
    't': finite_float, 'V': finite_float, 'effective_t': finite_float, 'effective_V': finite_float,
    'periodic': boolean, 'add_hermitian_conjugate': boolean, 'cell_offset': integer_list,
}
RECIPROCAL_FIELD_TYPES = {'kmesh': integer_list, 'shift': finite_float_list}
OCCUPATION_FIELD_TYPES = {'electrons_per_cell': finite_float, 'spin_degeneracy': integer}
# Free text and records that no solver reads. Every other unknown field is an error.
ANNOTATION_FIELDS = frozenset({'name', 'label', 'description', 'notes', 'metadata'})
SITE_FIELDS = ANNOTATION_FIELDS | SITE_FIELD_TYPES.keys() | {
    'sublattice', 'cell_index', 'basis_index', 'phononOmega', 'electronPhononG',
}
BOND_FIELDS = ANNOTATION_FIELDS | BOND_FIELD_TYPES.keys() | {'kind', 'offset'}
MODEL_FIELDS = ANNOTATION_FIELDS | {
    'schema', 'model', 'representation', 'solver', 'dimension', 'boundary', 'energy_unit', 'nelec',
    'spin_multiplicity', 'sites', 'nsites', 'bonds', 'lattice_vectors', 'occupation', 'reciprocal_space',
    # Builder records: the values that solvers use are stored on the sites and bonds.
    'preset', 'bond_modulation', 'geometry', 'geometry_coupled_hopping', 'geometry_coupled_interaction',
    'globals', 'phonons', 'cell', 'primitive_cell', 'graph',
}
# For these fields null means the same as leaving the field out.
NULLABLE_FIELDS = frozenset({'x', 'y', 'periodic', 'add_hermitian_conjugate', 'cell_offset', 'sigma'})


def _type_fields(item: Any, types: Dict[str, Callable[..., Any]], path: str, errors: List[str]) -> None:
    if not isinstance(item, dict):
        return
    for field in [name for name in types if name in item]:
        value = item[field]
        if value is None and field in NULLABLE_FIELDS:
            del item[field]
            continue
        try:
            typed = types[field](value, path + field)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        # An integer written for a real-valued field is already a number.
        item[field] = value if types[field] is finite_float and isinstance(value, int) else typed


def assign_bond_ids(bonds: Any) -> None:
    """Give unlabeled bonds stable IDs without reusing a declared ID."""
    if not isinstance(bonds, list):
        return
    used = set()
    for bond in bonds:
        if not isinstance(bond, dict) or 'id' not in bond:
            continue
        index = integer(bond['id'], 'bond.id')
        if index in used:
            raise ValueError('Bond ids must be unique')
        used.add(index)
    candidate = 0
    for bond in bonds:
        if isinstance(bond, dict) and 'id' not in bond:
            while candidate in used:
                candidate += 1
            bond['id'] = candidate
            candidate += 1


def type_model_fields(spec: Dict[str, Any]) -> List[str]:
    """Give every numeric and boolean model field its declared type in place.

    Later steps read these fields directly, so a string such as "false" or "8.0"
    must not reach them. A value that cannot be converted is kept and reported.
    """
    errors: List[str] = []
    for name, types in (('site', SITE_FIELD_TYPES), ('bond', BOND_FIELD_TYPES)):
        items = spec.get(name + 's')
        for index, item in enumerate(items if isinstance(items, list) else []):
            _type_fields(item, types, '{0}[{1}].'.format(name, index), errors)
    try:
        assign_bond_ids(spec.get('bonds'))
    except ValueError as exc:
        errors.append(str(exc))
    # The checks of these fields report a value that stays unconverted.
    _type_fields(spec, {'nelec': integer_list, 'dimension': integer}, '', [])
    if isinstance(spec.get('boundary'), str):
        spec['boundary'] = spec['boundary'].strip().lower()
    if normalize_model_representation(spec.get('representation')) != 'bloch':
        return errors

    vectors = spec.get('lattice_vectors')
    if isinstance(vectors, (list, tuple)):
        spec['lattice_vectors'] = vectors = list(vectors)
        for index in range(len(vectors)):
            try:
                vectors[index] = finite_float_list(vectors[index], 'lattice_vectors[{0}]'.format(index))
            except ValueError as exc:
                errors.append(str(exc))
    _type_fields(spec.get('occupation'), OCCUPATION_FIELD_TYPES, 'occupation.', errors)
    reciprocal = spec.get('reciprocal_space')
    if isinstance(reciprocal, dict):
        root = 'reciprocal_space.'
        _type_fields(reciprocal, RECIPROCAL_FIELD_TYPES, root, errors)
        _type_fields(reciprocal.get('dos'), {'points': integer, 'sigma': finite_float}, root + 'dos.', errors)
        path = reciprocal.get('path')
        _type_fields(path, {'points_per_segment': integer}, root + 'path.', errors)
        points = path.get('points') if isinstance(path, dict) else None
        for index, point in enumerate(points if isinstance(points, list) else []):
            _type_fields(point, {'k': finite_float_list}, '{0}path.points[{1}].'.format(root, index), errors)
    return errors


def _boundary_error(spec: Dict[str, Any], representation: str) -> Optional[str]:
    """Report a declared boundary that the bonds or the representation contradict."""
    declared = spec.get('boundary')
    if declared is None:
        return None
    if declared not in ('open', 'periodic'):
        return 'boundary must be open or periodic'
    if declared == 'periodic':
        return None
    if representation == 'bloch':
        return 'boundary=open contradicts representation=bloch, which is always periodic'
    bonds = spec.get('bonds')
    if not isinstance(bonds, list):
        return None  # The model validator reports malformed containers separately.
    marked = [str(bond.get('id', index)) for index, bond in enumerate(bonds)
              if isinstance(bond, dict) and bond.get('periodic') is True]
    if marked:
        return ('boundary=open contradicts the bonds marked periodic (ids {0}). Remove these bonds, '
                'or declare boundary=periodic'.format(', '.join(marked[:5]) + (', ...' if len(marked) > 5 else '')))
    return None


def _unknown_fields(spec: Dict[str, Any]) -> List[str]:
    """Report values that no solver would read, instead of running without them."""
    def section(parent, name):
        value = parent.get(name)
        return value if isinstance(value, dict) else {}

    def rows(parent, name):
        value = parent.get(name)
        return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []

    reciprocal = section(spec, 'reciprocal_space')
    path = section(reciprocal, 'path')
    errors = []
    for name, entries, allowed in (
        ('model', [spec], MODEL_FIELDS),
        ('site', rows(spec, 'sites'), SITE_FIELDS),
        ('bond', rows(spec, 'bonds'), BOND_FIELDS),
        ('occupation', [section(spec, 'occupation')], OCCUPATION_FIELD_TYPES.keys() | {'mode'}),
        ('reciprocal_space', [reciprocal], RECIPROCAL_FIELD_TYPES.keys() | {'scheme', 'path', 'dos'}),
        ('reciprocal_space.path', [path], {'mode', 'points_per_segment', 'points'}),
        ('reciprocal_space.path.points', rows(path, 'points'), {'k', 'label'}),
        ('reciprocal_space.dos', [section(reciprocal, 'dos')], {'points', 'sigma'}),
    ):
        unknown = {str(field) for entry in entries for field in entry} - allowed
        if unknown:
            message = 'Unknown {0} field(s): {1}. Accepted fields: {2}.'.format(
                name, ', '.join(sorted(unknown)), ', '.join(sorted(allowed)))
            if name == 'model':
                message += ' Set U and epsilon on each site, and t and V on each bond.'
            errors.append(message)
    recorded = section(spec, 'globals')
    for name, fields in (('site', ('U', 'epsilon')), ('bond', ('t', 'V'))):
        for field in fields:
            if recorded.get(field) in (None, 0) or all(
                    field in item or 'effective_' + field in item for item in rows(spec, name + 's')):
                continue
            errors.append('globals.{0} only records a value and is not used by the solvers. '
                          'Set {0} on each {1}.'.format(field, name))
    return errors


def _with_defaults(parent: Dict[str, Any], name: str, defaults: Dict[str, Any]) -> None:
    """Complete an object that is absent or partial.

    Anything else that was written there stays, so that validation reports it.
    """
    section = parent.setdefault(name, {})
    if isinstance(section, dict):
        for key, value in defaults.items():
            section.setdefault(key, value)


def check_site_count(spec: Dict[str, Any], count: int) -> None:
    if spec.get('nsites') is not None and integer(spec['nsites'], 'nsites') != count:
        raise ValueError(f'nsites does not match the {count} listed sites')


def normalize_model_spec(raw_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Fill in omitted settings. A value that was given is never replaced."""
    spec = copy.deepcopy(raw_spec)
    type_model_fields(spec)
    spec.setdefault('schema', MODEL_HAMILTONIAN_SCHEMA)
    spec.setdefault('model', 'hubbard')
    representation = normalize_model_representation(spec.get('representation'))
    spec['representation'] = representation
    spec.setdefault('solver', default_model_solver(representation))
    spec.setdefault('energy_unit', 'a.u.')
    if 'nelec' in spec and isinstance(spec['nelec'], tuple):
        spec['nelec'] = list(spec['nelec'])
    for site in spec['sites'] if isinstance(spec.get('sites'), list) else []:
        if isinstance(site, dict) and isinstance(site.get('cell_index'), tuple):
            site['cell_index'] = list(site['cell_index'])
    if representation == 'finite_cluster':
        nelec = spec.get('nelec')
        if isinstance(nelec, (list, tuple)) and len(nelec) == 2:
            try:
                derived_multiplicity = abs(integer(nelec[0]) - integer(nelec[1])) + 1
            except ValueError:
                derived_multiplicity = None
            if derived_multiplicity is not None:
                spec.setdefault('spin_multiplicity', derived_multiplicity)
    if representation == 'bloch':
        dimension = _dimension_value(spec.setdefault('dimension', 1))
        spec.setdefault('boundary', 'periodic')
        # The number of electrons has no default: like nelec of a cluster, it is part of the model.
        _with_defaults(spec, 'occupation', {'mode': 'filling', 'spin_degeneracy': 2})
        _with_defaults(spec, 'reciprocal_space', {
            'kmesh': [100] if dimension == 1 else [30, 30], 'scheme': 'gamma_centered', 'shift': [0.0] * dimension,
        })
        reciprocal_space = spec['reciprocal_space']
        if isinstance(reciprocal_space, dict):
            _with_defaults(reciprocal_space, 'path', {'mode': 'automatic', 'points_per_segment': 80})
            _with_defaults(reciprocal_space, 'dos', {'points': 401, 'sigma': None})
    return ensure_model_spec_graph(spec)


def _dimension_value(value: Any) -> int:
    return value if value in (1, 2) else 1


def _as_int(value: Any, field: str, errors: List[str], default: int = 0) -> int:
    try:
        return integer(value, field)
    except ValueError as exc:
        errors.append(str(exc))
        return default


def _all_numbers(values: Any, length: Optional[int] = None) -> bool:
    """Whether type_model_fields converted this list, with the expected length."""
    return (isinstance(values, list) and length in (None, len(values))
            and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values))


def _validate_bloch_spec(spec: Dict[str, Any], sites: List[Any], errors: List[str]) -> None:
    dimension = spec.get('dimension', 1)
    if type(dimension) is not int or dimension not in (1, 2):
        errors.append('Bloch Model Hamiltonians currently support dimension 1 or 2')
        return

    lattice_vectors = spec.get('lattice_vectors')
    if not isinstance(lattice_vectors, list) or len(lattice_vectors) != dimension:
        errors.append('lattice_vectors must contain one vector per periodic dimension')
        lattice_vectors = []
    parsed_vectors = []
    for index, vector in enumerate(lattice_vectors):
        if not isinstance(vector, (list, tuple)) or len(vector) < dimension or len(vector) > 3:
            errors.append('lattice_vectors[{0}] must contain {1}-3 numeric components'.format(index, dimension))
            continue
        if _all_numbers(vector):
            parsed_vectors.append(vector)
    if len(parsed_vectors) == dimension:
        if len({len(vector) for vector in parsed_vectors}) != 1:
            errors.append('lattice_vectors must all have the same number of components')
        elif dimension == 1:
            if math.sqrt(sum(value * value for value in parsed_vectors[0])) <= 1e-12:
                errors.append('lattice_vectors must define a nonzero primitive vector')
        else:
            a = parsed_vectors[0]
            b = parsed_vectors[1]
            if len(a) == 2 and len(b) == 2:
                area = a[0] * b[1] - a[1] * b[0]
            else:
                a3 = a + [0.0] * (3 - len(a))
                b3 = b + [0.0] * (3 - len(b))
                cross = [
                    a3[1] * b3[2] - a3[2] * b3[1],
                    a3[2] * b3[0] - a3[0] * b3[2],
                    a3[0] * b3[1] - a3[1] * b3[0],
                ]
                area = math.sqrt(sum(value * value for value in cross))
            if abs(area) <= 1e-12:
                errors.append('lattice_vectors must be linearly independent')

    occupation = spec.get('occupation')
    if not isinstance(occupation, dict):
        errors.append('Bloch Model Hamiltonian spec requires an occupation object')
    else:
        mode = str(occupation.get('mode') or '').strip().lower()
        if mode != 'filling':
            errors.append('occupation.mode must be filling')
        electrons = occupation.get('electrons_per_cell')
        capacity = 2.0 * len(sites)
        if electrons is None and 'electrons_per_cell' not in occupation:
            errors.append('occupation.electrons_per_cell is required')
        elif not _all_numbers([electrons]) or electrons < 0 or electrons > capacity + 1e-12:
            errors.append('occupation.electrons_per_cell must be between 0 and {0:g}'.format(capacity))
        if occupation.get('spin_degeneracy', 2) != 2:
            errors.append('occupation.spin_degeneracy must be 2 for the current tight-binding solver')

    reciprocal = spec.get('reciprocal_space')
    if not isinstance(reciprocal, dict):
        errors.append('Bloch Model Hamiltonian spec requires reciprocal_space settings')
        return
    kmesh = reciprocal.get('kmesh')
    kpoint_count = None
    if not _all_numbers(kmesh, dimension) or min(kmesh) <= 0:
        errors.append('reciprocal_space.kmesh must contain one positive integer per periodic dimension')
    else:
        kpoint_count = math.prod(kmesh)
        if kpoint_count > MAX_BLOCH_KPOINTS:
            errors.append(
                'reciprocal_space.kmesh contains {0} k-points; the current limit is {1}'.format(
                    kpoint_count,
                    MAX_BLOCH_KPOINTS,
                )
            )
    scheme = str(reciprocal.get('scheme') or '').strip().lower().replace('-', '_')
    if scheme not in ('gamma_centered', 'monkhorst_pack'):
        errors.append('reciprocal_space.scheme must be gamma_centered or monkhorst_pack')
    if not _all_numbers(reciprocal.get('shift'), dimension):
        errors.append('reciprocal_space.shift must contain one numeric value per periodic dimension')

    path = reciprocal.get('path')
    path_vertex_count = 4 if dimension == 2 else 3
    points_per_segment_value = None
    if not isinstance(path, dict):
        errors.append('reciprocal_space.path must be an object')
    else:
        mode = str(path.get('mode') or '').strip().lower()
        if mode not in ('automatic', 'custom'):
            errors.append('reciprocal_space.path.mode must be automatic or custom')
        points_per_segment = path.get('points_per_segment', 80)
        if not _all_numbers([points_per_segment]) or points_per_segment < 2:
            errors.append('reciprocal_space.path.points_per_segment must be an integer of at least 2')
        else:
            points_per_segment_value = points_per_segment
        if mode == 'custom':
            points = path.get('points')
            if not isinstance(points, list) or len(points) < 2:
                errors.append('reciprocal_space.path.points must contain at least two labeled k-points')
            else:
                path_vertex_count = len(points)
                if path_vertex_count > MAX_BLOCH_PATH_VERTICES:
                    errors.append(
                        'reciprocal_space.path.points contains {0} vertices; the current limit is {1}'.format(
                            path_vertex_count,
                            MAX_BLOCH_PATH_VERTICES,
                        )
                    )
                for index, point in enumerate(points):
                    coordinates = point.get('k') if isinstance(point, dict) else None
                    if not _all_numbers(coordinates, dimension):
                        errors.append('reciprocal_space.path.points[{0}].k must match the periodic dimension'.format(index))
        if points_per_segment_value is not None and path_vertex_count >= 2:
            path_point_count = 1 + (path_vertex_count - 1) * (points_per_segment_value - 1)
            if path_point_count > MAX_BLOCH_PATH_POINTS:
                errors.append(
                    'reciprocal_space.path generates {0} k-points; the current limit is {1}'.format(
                        path_point_count,
                        MAX_BLOCH_PATH_POINTS,
                    )
                )

    dos = reciprocal.get('dos')
    dos_point_count = None
    if not isinstance(dos, dict):
        errors.append('reciprocal_space.dos must be an object')
    else:
        points = dos.get('points', 401)
        if not _all_numbers([points]) or points < 2:
            errors.append('reciprocal_space.dos.points must be an integer of at least 2')
        else:
            dos_point_count = points
            if dos_point_count > MAX_BLOCH_DOS_POINTS:
                errors.append(
                    'reciprocal_space.dos.points={0} exceeds the current limit of {1}'.format(
                        dos_point_count,
                        MAX_BLOCH_DOS_POINTS,
                    )
                )
        sigma = dos.get('sigma')
        if sigma is not None and (not _all_numbers([sigma]) or sigma <= 0):
            errors.append('reciprocal_space.dos.sigma must be positive or null for automatic broadening')
    if kpoint_count is not None and dos_point_count is not None and sites:
        dos_work_items = kpoint_count * len(sites) * dos_point_count
        if dos_work_items > MAX_BLOCH_DOS_WORK_ITEMS:
            errors.append(
                'Bloch DOS request requires {0} k-point/orbital/grid evaluations; the current limit is {1}. '
                'Reduce kmesh or reciprocal_space.dos.points.'.format(
                    dos_work_items,
                    MAX_BLOCH_DOS_WORK_ITEMS,
                )
            )


def add_reverse_hopping(bond: Dict[str, Any]) -> bool:
    """Omission and a legacy null both select an undirected bond."""
    flag = bond.get('add_hermitian_conjugate')
    return flag is None or boolean(flag, 'bond.add_hermitian_conjugate')


def bond_value(bond: Dict[str, Any], parameter: str) -> float:
    """Return the coefficient that solvers use. Builder presets may rescale the authored one."""
    return float(bond.get('effective_' + parameter, bond.get(parameter, 0.0)))


def physical_bonds(spec: Dict[str, Any]) -> List[tuple[list, list]]:
    """List each bond once, as its forward and its reverse records.

    An undirected bond has no reverse record. A directed bond needs one, and the
    two describe the same neighbor pair. Parallel bonds and periodic images stay
    separate. If parallel directed terms do not match one to one, only their sum
    is defined and they form a single bond.
    """
    bloch = normalize_model_representation(spec.get('representation')) == 'bloch'
    bonds: List[tuple[list, list]] = []
    directed: dict[tuple, tuple[list, list]] = {}
    for bond in spec.get('bonds') or []:
        if add_reverse_hopping(bond):
            bonds.append(([bond], []))
            continue
        source, target = bond.get('source'), bond.get('target')
        offset = tuple(bond.get('cell_offset') or ()) if bloch else ()
        reverse = (target, source, tuple(-item for item in offset))
        if reverse in directed:
            directed[reverse][1].append(bond)
        else:
            directed.setdefault((source, target, offset), ([], []))[0].append(bond)
    for pair in directed.values():
        forward, backward = (sorted(records, key=lambda bond: bond_value(bond, 't')) for records in pair)
        if len(forward) == len(backward) and all(
                math.isclose(bond_value(a, 't'), bond_value(b, 't'), abs_tol=1e-12, rel_tol=0.0)
                for a, b in zip(forward, backward)):
            bonds.extend(([a], [b]) for a, b in zip(forward, backward))
        else:
            bonds.append(pair)
    return bonds


def physical_bond_values(spec: Dict[str, Any], parameter: str) -> List[float]:
    """Return one value per physical bond. V couples the pair, so its records add up."""
    return [
        sum(bond_value(bond, parameter) for bond in (forward + backward if parameter == 'V' else forward))
        for forward, backward in physical_bonds(spec)
    ]


def _check_directed_bonds(spec: Dict[str, Any], solver: str, bloch: bool) -> None:
    for forward, backward in physical_bonds(spec):
        if add_reverse_hopping(forward[0]):
            continue
        if solver in ('kuhf', 'dmet'):
            raise ValueError(f'{solver} requires undirected bonds with add_hermitian_conjugate enabled')
        i, j = forward[0]['source'], forward[0]['target']
        amplitudes = [sum(bond_value(bond, 't') for bond in records) for records in (forward, backward)]
        # The Bloch solver applies the same tolerance to every sampled k-point.
        if not math.isclose(*amplitudes, abs_tol=1e-10 if bloch else 1e-12, rel_tol=0.0):
            offset = f' and cell offset {forward[0].get("cell_offset")}' if bloch else ''
            raise ValueError(f'Non-Hermitian hopping for sites {i} and {j}{offset}. Add the reverse term '
                             'or enable add_hermitian_conjugate.')
        # V couples the pair as a whole, so each direction would add it again.
        if not bloch and all(any(bond_value(bond, 'V') for bond in records) for records in (forward, backward)):
            raise ValueError(f'V is set on both directions between sites {i} and {j} and would count twice. '
                             'Set it on one direction or use one undirected bond.')


# method.restricted selects the HF state behind these solvers' reference and correlation energies.
_HF_REFERENCE_SOLVERS = ('mp2', 'ccsd', 'ccsd_t', 'fci', 'block2_dmrg')


def validate_model_hamiltonian_spec(
    spec: Dict[str, Any], solver_name: Any = None, *, restricted: Optional[bool] = None,
) -> List[str]:
    errors: List[str] = []
    if not isinstance(spec, dict):
        return ['Model Hamiltonian spec must be an object']
    spec = copy.deepcopy(spec)
    errors.extend(type_model_fields(spec))
    errors.extend(_unknown_fields(spec))
    representation = normalize_model_representation(spec.get('representation'))
    solver_name = normalize_solver_name(
        solver_name or spec.get('solver') or default_model_solver(representation)
    )

    if spec.get('schema') not in (None, MODEL_HAMILTONIAN_SCHEMA):
        errors.append('Unsupported Model Hamiltonian schema: {0}'.format(spec.get('schema')))

    model_name = str(spec.get('model', 'hubbard')).strip().lower()
    registry = default_registry()
    model_capability = registry.capability(
        model_name, namespace='model_hamiltonian.model'
    )
    if model_capability is not None and not model_capability.backend_allowed:
        detail = '; '.join(model_capability.limitations) or 'not executable by the backend'
        errors.append('{0} model Hamiltonians are {1}: {2}'.format(model_capability.label, model_capability.status, detail))
    elif model_name not in SUPPORTED_MODEL_HAMILTONIANS:
        errors.append('Unsupported Model Hamiltonian model: {0}'.format(model_name))

    solver_capability = registry.capability(
        solver_name, namespace='model_hamiltonian.solver'
    )
    if solver_capability is not None and not solver_capability.backend_allowed:
        detail = '; '.join(solver_capability.limitations) or 'not executable by the backend'
        errors.append('{0} model Hamiltonian solver is {1}: {2}'.format(solver_capability.label, solver_capability.status, detail))
    elif solver_name not in SUPPORTED_MODEL_SOLVERS:
        errors.append('Unsupported Model Hamiltonian solver: {0}'.format(solver_name))

    if restricted is not None:
        if not isinstance(restricted, bool):
            errors.append('method.restricted must be a boolean.')
        elif solver_name not in _HF_REFERENCE_SOLVERS and (restricted or solver_name != 'kuhf'):
            errors.append(
                f'Solver {solver_name} does not accept method.restricted={restricted}. ' + (
                    'Set solver.options.reference instead.' if solver_name == 'dmet'
                    else 'It has no selectable mean-field reference.'
                )
            )

    if representation not in MODEL_HAMILTONIAN_REPRESENTATIONS:
        errors.append('Unsupported Model Hamiltonian representation: {0}'.format(representation))
    elif representation == 'bloch' and solver_name != 'tight_binding':
        errors.append('Bloch Model Hamiltonians currently require the tight_binding solver')
    elif representation == 'finite_cluster' and solver_name == 'tight_binding':
        errors.append('The tight_binding solver requires representation=bloch')

    boundary_error = _boundary_error(spec, representation)
    if boundary_error:
        errors.append(boundary_error)

    sites = spec.get('sites')
    if not isinstance(sites, list) or not sites:
        errors.append('Model Hamiltonian spec must contain at least one site')
        sites = []
    site_ids = []
    for index, site in enumerate(sites):
        if not isinstance(site, dict):
            errors.append('site[{0}] must be an object'.format(index))
            continue
        site_id = _as_int(site.get('id'), 'site[{0}].id'.format(index), errors, default=index)
        site_ids.append(site_id)
    try:
        check_site_count(spec, len(sites))
    except ValueError as exc:
        errors.append(str(exc))
    if len(site_ids) != len(set(site_ids)):
        errors.append('Site ids must be unique')
    site_id_set = set(site_ids)

    if representation == 'finite_cluster':
        nelec = spec.get('nelec')
        if not isinstance(nelec, (list, tuple)) or len(nelec) != 2:
            errors.append('nelec must be a two-item list: [nalpha, nbeta]')
        else:
            nalpha = _as_int(nelec[0], 'nelec[0]', errors)
            nbeta = _as_int(nelec[1], 'nelec[1]', errors)
            if restricted and nalpha != nbeta:
                errors.append('A restricted model reference requires equal alpha and beta electron counts.')
            if nalpha < 0 or nbeta < 0:
                errors.append('nelec values must be non-negative')
            if sites and max(nalpha, nbeta) > len(sites):
                errors.append(
                    'nelec exceeds the spin-orbital capacity of the model: '
                    'at most {0} electrons per spin'.format(len(sites))
                )
            multiplicity = _as_int(
                spec.get('spin_multiplicity', abs(nalpha - nbeta) + 1),
                'spin_multiplicity',
                errors,
            )
            if multiplicity < 1:
                errors.append('spin_multiplicity must be a positive integer')
            elif multiplicity != abs(nalpha - nbeta) + 1:
                errors.append(
                    'spin_multiplicity must equal |nalpha-nbeta|+1 for the selected highest-weight sector'
                )
    elif representation == 'bloch':
        _validate_bloch_spec(spec, sites, errors)

    bonds = spec.get('bonds', [])
    if not isinstance(bonds, list):
        errors.append('bonds must be a list')
        bonds = []
    for index, bond in enumerate(bonds):
        if not isinstance(bond, dict):
            errors.append('bond[{0}] must be an object'.format(index))
            continue
        source = _as_int(bond.get('source'), 'bond[{0}].source'.format(index), errors)
        target = _as_int(bond.get('target'), 'bond[{0}].target'.format(index), errors)
        if source not in site_id_set:
            errors.append('bond[{0}].source references an unknown site'.format(index))
        if target not in site_id_set:
            errors.append('bond[{0}].target references an unknown site'.format(index))
        if representation == 'bloch':
            cell_offset = bond.get('cell_offset')
            dimension = _dimension_value(spec.get('dimension'))
            if not _all_numbers(cell_offset, dimension):
                errors.append('bond[{0}].cell_offset must contain one integer per periodic dimension'.format(index))
            elif source == target and not any(cell_offset):
                errors.append('bond[{0}] cannot be an on-site zero-cell-offset bond; use site epsilon instead'.format(index))

    if not errors:
        try:
            _check_directed_bonds(spec, solver_name, representation == 'bloch')
        except ValueError as exc:
            errors.append(str(exc))
    return list(dict.fromkeys(errors))


def normalize_solver_name(value: Any) -> str:
    raw = str(value or 'fci')
    registry = default_registry()
    for namespace in ('model_hamiltonian.solver', 'embedding.method'):
        canonical = registry.canonical_capability_id(raw, namespace=namespace)
        if canonical is not None:
            return canonical
    return raw
