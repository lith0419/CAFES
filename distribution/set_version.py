#!/usr/bin/env python3
"""Set the release version in every file that states it. Run from the checkout:

    python distribution/set_version.py 0.3.2

The version in pyproject.toml is the reference. The PyPI name "cafes", the
citation file, the documentation and the workshop must state the same one.
Every mention of the current version in these files is replaced, so they must
describe an old problem by the last version that has it, not by the one that
fixed it.
Saved notebook outputs are not edited: run workshop/execute_notebooks.py.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'pyproject.toml',
    'distribution/cafes/pyproject.toml',
    'CITATION.cff',
    'docs/guides/installation.md',
    'docs/pypi-description.md',
    'workshop/README.md',
    'workshop/check_env.py',
    'workshop/requirements.txt',
)
VERSION = r'[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?'


def current_version(root: Path = ROOT) -> str:
    text = (root / 'pyproject.toml').read_text(encoding='utf-8')
    return re.search(r'(?m)^version = "({0})"$'.format(VERSION), text).group(1)


def files_without(version: str, root: Path = ROOT) -> list[str]:
    return [name for name in FILES if not _whole(version).search((root / name).read_text(encoding='utf-8'))]


def _whole(version: str) -> re.Pattern[str]:
    """Match 0.3.1 but not the start of 0.3.1rc6 or 0.3.10."""
    return re.compile(r'(?<![0-9.]){0}(?!\.?[0-9]|a[0-9]|b[0-9]|rc[0-9])'.format(re.escape(version)))


def main(arguments: list[str]) -> int:
    if len(arguments) != 1 or not re.fullmatch(VERSION, arguments[0]):
        print(__doc__, file=sys.stderr)
        return 2
    old, new = current_version(), arguments[0]
    missing = files_without(old)
    if missing:  # Changing the other files would hide which version these state.
        print('These files do not state version {0}: {1}'.format(old, ', '.join(missing)), file=sys.stderr)
        return 1
    for name in FILES:
        path = ROOT / name
        path.write_text(_whole(old).sub(new, path.read_text(encoding='utf-8')), encoding='utf-8')
        print('{0}: {1} -> {2}'.format(name, old, new))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
