"""Build an isolated, reproducible libdmet2 wheel from an unmodified upstream tree.

This is a namespace transformation, not an upstream numerical compatibility patch.
Only Python NAME tokens equal to ``libdmet`` are changed.  Build-time validation
does not import or execute upstream code, and never writes into the source tree.
Run this standard-library-only tool from a CAFES source checkout; it is not part
of the installed runtime provider package.
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tokenize
import zipfile


NAMESPACE = 'libdmet2'
DISTRIBUTION = 'cafes-libdmet2'
REWRITER_VERSION = '2'
# Audited upstream README declares GPL v3 with no project-specific or-later grant.
# Per-file notices and the supplied root LICENSE are retained without alteration.
UPSTREAM_LICENSE_EXPRESSION = 'GPL-3.0-only'
_SKIP_DIRS = {'__pycache__', '.git', '.hg', '.svn', '.pytest_cache', '.mypy_cache',
              '.ruff_cache', '.venv', 'venv', 'build', 'dist'}
_SKIP_SUFFIXES = {'.pyc', '.pyo', '.whl', '.egg'}
_COMPILED_SUFFIXES = {'.so', '.dylib', '.dll', '.pyd', '.o', '.a', '.lib'}
_NEW_API = {'dmet/rdmet.py': 'RDMET', 'basis/trans_1e.py': None,
            'lo/make_lo.py': 'get_iao', 'solver/fci_solver.py': 'FCI',
            'solver/cc_solver.py': 'CCSolver'}
_PREVIEW_API = ('dmet/Hubbard.py', 'routine/slater.py', 'basis_transform/make_basis.py')
_DYNAMIC_ROOTS = {'importlib', 'runpy', 'pkgutil', 'pkg_resources', 'imp'}
_DYNAMIC_CALLS = {'__import__', 'eval', 'exec', 'import_module', 'find_spec',
                  'run_module', 'load_module', 'spec_from_file_location'}
_MODULE_STRING = re.compile(r'(?<![\w])libdmet(?:\.|[/\\])')


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _tree_hash(files):
    digest = hashlib.sha256()
    for name, content in sorted(files.items()):
        digest.update(name.encode('utf-8') + b'\0' + content + b'\0')
    return digest.hexdigest()


def _decode_python(content, path):
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(content).readline)
        text = content.decode(encoding)
        return text, encoding, ast.parse(text, filename=path)
    except (SyntaxError, UnicodeError, LookupError) as exc:
        raise ValueError(f'Cannot parse upstream Python file {path}: {exc}') from exc


def _docstring_nodes(tree):
    result = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    result.add(value)
        # Upstream __init__.py assigns a formatted banner to __doc__.
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == '__doc__' for target in node.targets
        ):
            result.update(child for child in ast.walk(node.value) if isinstance(child, ast.Constant))
    return result


def _check_static_namespace(tree, path):
    docstrings = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            dynamic = any(alias.name.split('.')[0] in _DYNAMIC_ROOTS for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            dynamic = ((node.module or '').split('.')[0] in _DYNAMIC_ROOTS or
                       any(alias.name in _DYNAMIC_CALLS for alias in node.names))
        elif isinstance(node, ast.Call):
            target = node.func
            dynamic = (isinstance(target, ast.Name) and target.id in _DYNAMIC_CALLS) or (
                isinstance(target, ast.Attribute) and target.attr in _DYNAMIC_CALLS)
        else:
            dynamic = False
        if dynamic:
            raise ValueError(f'Unsupported dynamic import/execution mechanism in {path}:{node.lineno}')
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docstrings:
            if node.value.strip() == 'libdmet' or _MODULE_STRING.search(node.value):
                raise ValueError(f'Unsupported namespace module string in {path}:{node.lineno}')


def _rewrite_python(content, path):
    source, encoding, tree = _decode_python(content, path)
    _check_static_namespace(tree, path)
    # Edit exact token spans, preserving every other byte, including whitespace,
    # comments, docstrings, line endings, encoding cookies and output messages.
    # tokenize's readline counts LF, not the additional Unicode separators
    # recognized by str.splitlines (e.g. a legal indentation form feed).
    offsets = [0] + [match.end() for match in re.finditer('\n', source)]
    edits = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.NAME and token.string == 'libdmet':
            start = offsets[token.start[0] - 1] + token.start[1]
            end = offsets[token.end[0] - 1] + token.end[1]
            edits.append((start, end))
    rewritten = source
    for start, end in reversed(edits):
        rewritten = rewritten[:start] + NAMESPACE + rewritten[end:]
    transformed = ast.parse(rewritten, filename=path)
    for node in ast.walk(transformed):
        # Older tokenize versions treat f-string expressions as part of a single
        # STRING token. Never silently leave such a package reference unchanged.
        if isinstance(node, ast.Name) and node.id == 'libdmet':
            raise ValueError(f'Untransformed namespace reference in {path}:{node.lineno}')
        modules = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                   [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
        if any(name == 'libdmet' or name.startswith('libdmet.') for name in modules):
            raise ValueError(f'Untransformed internal import in {path}:{node.lineno}')
    compile(transformed, path, 'exec')
    return rewritten.encode(encoding), len(edits)


def _source_files(source_root):
    package = source_root / 'libdmet'
    if not package.is_dir() or package.is_symlink():
        raise ValueError('Expected a real upstream libdmet package directory in --source-root')
    files = {}

    def visit(directory):
        for path in sorted(directory.iterdir()):
            if path.is_symlink():
                raise ValueError(f'Symlinks are unsupported in the source package: {path}')
            if path.is_dir():
                if path.name not in _SKIP_DIRS and not path.name.endswith(('.egg-info', '.dist-info')):
                    visit(path)
            elif path.is_file():
                if path.suffix.lower() in _COMPILED_SUFFIXES:
                    raise ValueError(f'Compiled extensions are unsupported: {path}')
                if path.suffix.lower() not in _SKIP_SUFFIXES and path.name != '.DS_Store':
                    files[path.relative_to(source_root).as_posix()] = path.read_bytes()
            else:
                raise ValueError(f'Unsupported source filesystem entry: {path}')

    visit(package)
    for name in ('LICENSE', 'README.md'):
        path = source_root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Upstream {name} must be a regular file')
        files[name] = path.read_bytes()
    if any('libdmet/' + path in files for path in _PREVIEW_API):
        raise ValueError('Refusing the legacy libdmet preview API or a mixed source tree')
    for relative, symbol in _NEW_API.items():
        name = 'libdmet/' + relative
        if name not in files:
            raise ValueError(f'Missing libdmet2 native API file: {relative}')
        _, _, tree = _decode_python(files[name], name)
        if symbol and not any(isinstance(node, (ast.ClassDef, ast.FunctionDef)) and
                              node.name == symbol for node in tree.body):
            raise ValueError(f'Missing libdmet2 native API symbol: {relative}:{symbol}')
    if 'libdmet/__init__.py' not in files:
        raise ValueError('Missing upstream libdmet/__init__.py')
    if 'libdmet/_namespace_manifest.json' in files:
        raise ValueError('The source already contains a namespace manifest')
    return files


def _upstream_version(content):
    _, _, tree = _decode_python(content, 'libdmet/__init__.py')
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and
                                               target.id == '__version__' for target in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str) and re.fullmatch(r'\d+(?:\.\d+)*', value):
                return value
    raise ValueError('Upstream __version__ must be a literal numeric release version')


def _wheel_bytes(files, dist_info):
    rows = []
    for name, content in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b'=').decode('ascii')
        rows.append((name, 'sha256=' + digest, len(content)))
    record_name = dist_info + '/RECORD'
    rows.append((record_name, '', ''))
    record = io.StringIO(newline='')
    csv.writer(record, lineterminator='\n').writerows(rows)
    files = {**files, record_name: record.getvalue().encode('utf-8')}
    output = io.BytesIO()
    # STORE avoids byte differences across zlib versions. Timestamps, order,
    # permissions and platform fields are all explicit and host-independent.
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name, content in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
    return output.getvalue()


def build_namespace_wheel(source_root, output):
    """Return the wheel path; identical existing output is safe to reuse."""
    source_path = Path(source_root).expanduser()
    if source_path.is_symlink():
        raise ValueError('The source root must not be a symlink')
    source_path = source_path.resolve(strict=True)
    output_path = Path(output).expanduser()
    if output_path.is_symlink():
        raise ValueError('The output directory must not be a symlink')
    output_path = output_path.resolve()
    if output_path == source_path or output_path.is_relative_to(source_path):
        raise ValueError('The output directory must be outside the upstream source tree')
    source_files = _source_files(source_path)
    source_hash = _tree_hash(source_files)
    upstream_version = _upstream_version(source_files['libdmet/__init__.py'])
    version = f'{upstream_version}+namespace.{REWRITER_VERSION}.{source_hash[:12]}'
    wheel_basename = f'{DISTRIBUTION.replace("-", "_")}-{version}'
    dist_info = wheel_basename + '.dist-info'
    wheel_files = {}
    file_table = {}
    for relative, original in sorted(source_files.items()):
        replacements = 0
        if relative.startswith('libdmet/'):
            target = NAMESPACE + relative[len('libdmet'):]
            transformed, replacements = (_rewrite_python(original, relative) if relative.endswith('.py')
                                         else (original, 0))
        else:
            target = dist_info + ('/licenses/LICENSE' if relative == 'LICENSE' else '/UPSTREAM_README.md')
            transformed = original
        wheel_files[target] = transformed
        file_table[relative] = {'wheel_path': target, 'source_sha256': _sha256(original),
                               'transformed_sha256': _sha256(transformed),
                               'name_replacements': replacements}
    manifest = {'schema': 'pyscf-agent.libdmet2-namespace/v1', 'upstream_version': upstream_version,
                'distribution': DISTRIBUTION, 'distribution_version': version,
                'source_sha256': source_hash, 'transformed_sha256': _tree_hash(wheel_files),
                'namespace': NAMESPACE, 'rewriter_version': REWRITER_VERSION, 'files': file_table}
    wheel_files[NAMESPACE + '/_namespace_manifest.json'] = (
        json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode('utf-8')
    wheel_files[dist_info + '/METADATA'] = (
        f'Metadata-Version: 2.4\nName: {DISTRIBUTION}\nVersion: {version}\n'
        'Summary: Independently namespaced libDMET2 source for PySCF Agent\n'
        f'Requires-Python: >=3.10\nLicense-Expression: {UPSTREAM_LICENSE_EXPRESSION}\n'
        'License-File: LICENSE\n'
        'Requires-Dist: numpy\nRequires-Dist: scipy\nRequires-Dist: h5py\n'
        'Requires-Dist: pyscf\nRequires-Dist: matplotlib\n'
        'Description-Content-Type: text/plain\n\n'
        'Derived from the supplied libDMET2 source tree. Original notices and license are retained.\n'
        'Python libdmet NAME tokens have been changed to libdmet2; numerical source is otherwise unchanged.\n'
        'See libdmet2/_namespace_manifest.json for original and transformed source identities.\n'
        'MPI, Block, DMRG and Wannier90 external runtimes are not bundled.\n').encode('utf-8')
    wheel_files[dist_info + '/WHEEL'] = (
        f'Wheel-Version: 1.0\nGenerator: pyscf-agent-libdmet2-namespace-{REWRITER_VERSION}\n'
        'Root-Is-Purelib: true\nTag: py3-none-any\n').encode('ascii')
    wheel_files[dist_info + '/top_level.txt'] = b'libdmet2\n'
    wheel_files[dist_info + '/NAMESPACE_NOTICE.txt'] = (
        'Namespace packaging modification, 2026-10-22.\n'
        'Distribution: cafes-libdmet2; Python namespace: libdmet2.\n'
        'This derivative is not an upstream official release.\n'
        'Only Python NAME tokens equal to libdmet were replaced; upstream source files were not modified.\n'
        'The complete packaged source, tests, data and per-file copyright notices are included.\n'
        'The upstream README is retained verbatim and describes the original libdmet installation.\n').encode('utf-8')
    payload = _wheel_bytes(wheel_files, dist_info)
    output_path.mkdir(parents=True, exist_ok=True)
    wheel_path = output_path / (wheel_basename + '-py3-none-any.whl')
    if wheel_path.is_symlink():
        raise ValueError(f'Refusing a symlink output wheel: {wheel_path}')
    try:
        with wheel_path.open('xb') as handle:
            handle.write(payload)
    except FileExistsError:
        if not wheel_path.is_file() or wheel_path.read_bytes() != payload:
            raise ValueError(f'Refusing to overwrite a different existing wheel: {wheel_path}') from None
    return wheel_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('dist/libdmet2'))
    args = parser.parse_args(argv)
    try:
        wheel = build_namespace_wheel(args.source_root, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(wheel)


if __name__ == '__main__':
    main()
