"""Discover the independently installed libdmet2 namespace without importing it."""

from __future__ import annotations

import ast
import importlib.util
import hashlib
import json
from pathlib import Path
import sys


def _spec(name):
    try:
        return importlib.util.find_spec(name)
    except (ImportError, ModuleNotFoundError, AttributeError, ValueError):
        return None


def _source_version(path):
    try:
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == '__version__'
                for target in node.targets
            ):
                value = ast.literal_eval(node.value)
                return str(value)
    except (OSError, SyntaxError, ValueError, TypeError):
        pass
    return ''


def _source_digest(root, relative_paths):
    digest = hashlib.sha256()
    try:
        for relative in sorted(relative_paths):
            content = (root / relative).read_bytes()
            digest.update(str(relative).encode('utf-8') + b'\0')
            digest.update(content + b'\0')
    except OSError:
        return ''
    return digest.hexdigest()


def libdmet2_availability():
    spec = _spec('libdmet2')
    origin = str(getattr(spec, 'origin', '') or '')
    root = Path(origin).resolve().parent if origin else None
    new_files = ('dmet/rdmet.py', 'basis/trans_1e.py', 'lo/make_lo.py',
                 'solver/fci_solver.py', 'solver/cc_solver.py')
    old_files = ('dmet/Hubbard.py', 'routine/slater.py', 'basis_transform/make_basis.py')
    new_api = bool(root and all((root / item).is_file() for item in new_files))
    model_files = ('dmet/udmet.py', 'mean_field/scf_model.py', 'system/lattice.py')
    missing_model_files = [name for name in model_files if not root or not (root / name).is_file()]
    old_api = bool(root and any((root / item).is_file() for item in old_files))
    family = ('mixed' if new_api and old_api else
              'libdmet2' if new_api else 'libdmet_preview' if old_api else 'unknown')
    mixed_modules = []
    for name, module in list(sys.modules.items()):
        if name != 'libdmet2' and not name.startswith('libdmet2.'):
            continue
        location = getattr(module, '__file__', None)
        if root and location and not Path(location).resolve().is_relative_to(root):
            mixed_modules.append(name)
        if name.startswith(('libdmet2.routine', 'libdmet2.basis_transform', 'libdmet2.dmet.Hubbard')):
            mixed_modules.append(name)
    missing = [name for name in ('numpy', 'scipy', 'h5py', 'pyscf') if _spec(name) is None]
    available = new_api and not old_api and not mixed_modules and not missing
    if spec is None:
        reason = ('The libdmet2 namespace is not installed on this execution target. '
                  'From a CAFES source checkout, build the namespaced wheel with '
                  'python tools/package_libdmet2_namespace.py --source-root PATH --output DIR '
                  'and install the resulting wheel on this execution target; '
                  'legacy libdmet can remain installed.')
    elif family != 'libdmet2':
        reason = 'Expected the libDMET2 API in namespace libdmet2, found {0} at {1}.'.format(family, origin)
    elif mixed_modules:
        reason = 'The libdmet2 namespace contains modules from different sources; restart after selecting one libdmet2 installation.'
    elif missing:
        reason = 'Missing optional dependencies: {0}.'.format(', '.join(missing))
    else:
        reason = ''
    source_paths = [path.relative_to(root) for path in root.rglob('*.py')] if new_api else []
    source_paths = [path for path in source_paths
                    if not any(part in ('test', 'tests', '__pycache__') for part in path.parts)]
    namespace_manifest = {}
    if root:
        try:
            namespace_manifest = json.loads((root / '_namespace_manifest.json').read_text(encoding='utf-8'))
            if not isinstance(namespace_manifest, dict):
                namespace_manifest = {}
            else:
                namespace_manifest = {
                    key: namespace_manifest[key] for key in (
                        'schema', 'upstream_version', 'distribution', 'distribution_version',
                        'namespace', 'source_sha256', 'transformed_sha256', 'rewriter_version',
                    ) if key in namespace_manifest
                }
        except (OSError, ValueError):
            pass
    return {
        'provider': 'provider.libdmet2', 'available': bool(available),
        'model_dmet_available': bool(available and not missing_model_files),
        'missing_model_files': missing_model_files,
        'import_namespace': 'libdmet2',
        'library_available': spec is not None, 'api_family': family,
        'module_path': origin, 'source_root': str(root.parent) if root else '',
        'version': _source_version(Path(origin)) if origin else '',
        'source_sha256': _source_digest(root, source_paths) if new_api else '',
        'api_fingerprint': _source_digest(root, new_files) if new_api else '',
        'namespace_manifest': namespace_manifest,
        'missing_dependencies': missing, 'mixed_modules': sorted(set(mixed_modules)),
        'supported_stages': (['embedding_preparation', 'periodic_dmet']
                             + (['model_dmet'] if not missing_model_files else [])) if available else [],
        'reason': reason,
    }
