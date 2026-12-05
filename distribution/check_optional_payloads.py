#!/usr/bin/env python3
"""Reject optional libDMET runtime payloads in CAFES distribution artifacts.

This is a release-policy check, not a general archive security scanner. It
allows CAFES's provider adapters and documentation; upstream runtimes and
user-built namespace wheels must be installed separately.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath


OPTIONAL_NAME = re.compile(r'^(?:cafes[-_.]libdmet2|libdmet2?|libdmet[-_.]preview)(?:$|[-_.])', re.I)
OPTIONAL_DISTRIBUTIONS = {'cafes-libdmet2', 'libdmet', 'libdmet2', 'libdmet-preview'}
REQUIREMENT_NAME = re.compile(r'^([A-Za-z0-9][A-Za-z0-9._-]*)')
ARCHIVE_SUFFIXES = ('.whl', '.zip', '.tar.gz', '.tgz', '.tar')


class DistributionPolicyError(ValueError):
    pass


def _reject(location: str, reason: str) -> None:
    raise DistributionPolicyError(
        f'{location}: {reason}; optional libDMET/libdmet2 runtimes must be '
        'built and installed separately, never bundled with CAFES'
    )


def _normalized_distribution_name(value: str) -> str:
    return re.sub(r'[-_.]+', '-', value.lower())


def _optional_requirement(value: str) -> bool:
    match = REQUIREMENT_NAME.match(value.strip())
    return bool(match and _normalized_distribution_name(match.group(1)) in OPTIONAL_DISTRIBUTIONS)


def check_requirements(path: Path) -> None:
    """Check direct inputs and fully resolved locks before network operations."""
    for number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        # Requirements may be named, direct URLs, or local wheel paths. This
        # also catches editable/direct upstream URLs without importing pip.
        tokens = re.split(r'[\s/\\@#=]+', line)
        if _optional_requirement(line) or any(OPTIONAL_NAME.match(token) for token in tokens):
            _reject(f'{path}:{number}', 'optional runtime requirement')
        if line.startswith(('-r ', '--requirement ', '-r=', '--requirement=')):
            _reject(f'{path}:{number}', 'nested requirement files are not allowed in release locks')


def _is_cafes_adapter(parts: tuple[str, ...], index: int) -> bool:
    # A staged tree/wheel has no enclosing folder; a source archive has one.
    # Nested runtime copies below the adapter are not part of this exception.
    prefix = parts[:index]
    if len(prefix) == 3:
        prefix = prefix[1:]
    return parts[index] in ('libdmet', 'libdmet2') and prefix == ('pyscf_agent', 'providers')


def _check_name(name: str, location: str, *, directory: bool = False) -> None:
    parts = PurePosixPath(name.replace('\\', '/')).parts
    for index, part in enumerate(parts):
        if not OPTIONAL_NAME.match(part):
            continue
        if directory or index < len(parts) - 1:
            normalized = _normalized_distribution_name(part)
            if normalized not in OPTIONAL_DISTRIBUTIONS \
                    and not part.endswith(('.dist-info', '.egg-info')):
                # A CAFES report directory such as libdmet2-2026-10-22 is
                # harmless. A checkout below any name is caught by its actual
                # libdmet/libdmet2 namespace or distribution metadata.
                continue
        if index == len(parts) - 1 and not directory and not (
            part.endswith(ARCHIVE_SUFFIXES)
            or part in ('libdmet.py', 'libdmet2.py')
            or part.endswith(('.so', '.pyd'))
        ):
            # Guides, JSON task examples and other CAFES-owned resources may
            # describe optional providers without containing their runtimes.
            continue
        if not _is_cafes_adapter(parts, index):
            _reject(location, f'optional runtime path {name!r}')
    if parts and parts[-1] == '_namespace_manifest.json':
        _reject(location, 'generated libdmet2 namespace payload manifest')


def _check_metadata(data: bytes, location: str) -> None:
    metadata = Parser().parsestr(data.decode('utf-8', errors='replace'))
    if _optional_requirement(metadata.get('Name', '')):
        _reject(location, f'optional runtime distribution {metadata["Name"]!r}')
    for requirement in metadata.get_all('Requires-Dist', []):
        if _optional_requirement(requirement):
            _reject(location, f'automatic optional runtime dependency {requirement!r}')


def _check_pyproject(data: bytes, location: str) -> None:
    # Python 3.10 is supported and has no stdlib TOML parser. Match only quoted
    # distribution requirements/names, not module paths or prose mentions.
    for value in re.findall(r'[\"\']([^\"\'\n]+)[\"\']', data.decode('utf-8')):
        requirement = re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]+\])?(?:\s*[<>=!~;@].*)?', value)
        if requirement and _optional_requirement(value):
            _reject(location, f'optional runtime package declaration {value!r}')


def _check_content(name: str, data: bytes, location: str, depth: int) -> None:
    if name.endswith(ARCHIVE_SUFFIXES):
        _check_archive(io.BytesIO(data), name, location, depth + 1)
    elif PurePosixPath(name).name in ('METADATA', 'PKG-INFO'):
        _check_metadata(data, location)
    elif PurePosixPath(name).name == 'pyproject.toml':
        _check_pyproject(data, location)


def _needs_content(name: str) -> bool:
    return name.endswith(ARCHIVE_SUFFIXES) or PurePosixPath(name).name in ('METADATA', 'PKG-INFO', 'pyproject.toml')


def _check_archive(source: object, name: str, location: str, depth: int = 0) -> None:
    if depth > 4:
        _reject(location, 'release archive nesting exceeds the supported four levels')
    try:
        if name.endswith(('.whl', '.zip')):
            with zipfile.ZipFile(source) as archive:
                for member in archive.infolist():
                    target = f'{location}!{member.filename}'
                    _check_name(member.filename, target, directory=member.is_dir())
                    if not member.is_dir() and _needs_content(member.filename):
                        _check_content(member.filename, archive.read(member), target, depth)
        else:
            kwargs = {'fileobj': source} if hasattr(source, 'read') else {'name': source}
            with tarfile.open(mode='r:*', **kwargs) as archive:
                for member in archive:
                    target = f'{location}!{member.name}'
                    _check_name(member.name, target, directory=member.isdir())
                    if member.issym() or member.islnk():
                        _check_name(member.linkname, target, directory=True)
                    if member.isfile() and _needs_content(member.name):
                        stream = archive.extractfile(member)
                        if stream is not None:
                            with stream:
                                _check_content(member.name, stream.read(), target, depth)
    except (tarfile.TarError, zipfile.BadZipFile, EOFError) as error:
        _reject(location, f'cannot inspect release archive ({error})')


def check_path(path: Path) -> None:
    if not path.exists():
        raise DistributionPolicyError(f'{path}: input does not exist')
    if path.is_dir():
        for current, directories, files in os.walk(path, followlinks=False):
            for basename in sorted(directories + files):
                child = Path(current) / basename
                relative = child.relative_to(path).as_posix()
                _check_name(relative, str(child), directory=child.is_dir())
                if child.is_symlink():
                    _check_name(os.readlink(child), str(child), directory=child.is_dir())
                elif child.is_file() and _needs_content(relative):
                    if relative.endswith(ARCHIVE_SUFFIXES):
                        _check_archive(child, relative, str(child))
                    else:
                        _check_content(relative, child.read_bytes(), str(child), 0)
    else:
        _check_name(path.name, str(path))
        if path.name.endswith(ARCHIVE_SUFFIXES):
            _check_archive(path, path.name, str(path))
        elif _needs_content(path.name):
            _check_content(path.name, path.read_bytes(), str(path), 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*', type=Path, help='staged tree, wheelhouse, wheel or source archive')
    parser.add_argument('--requirements', action='append', default=[], type=Path, help='input or lock to check before resolving/downloading')
    args = parser.parse_args(argv)
    if not args.paths and not args.requirements:
        parser.error('supply a distribution path or --requirements file')
    try:
        for requirement in args.requirements:
            check_requirements(requirement)
        for path in args.paths:
            check_path(path)
    except (DistributionPolicyError, OSError, UnicodeError) as error:
        print(f'[distribution-policy] {error}', file=sys.stderr)
        return 1
    print('[distribution-policy] no optional libDMET runtime payloads or dependencies')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
