#!/usr/bin/env python3
"""Compare a built sdist with the files that Git tracks, and look for access links.

An sdist is made from the working tree, so it can pick up local files, and it
can hide that a required file was never added to Git. A saved notebook output
can hold a link with the access token of a Web server. Run from the checkout:

    python distribution/check_sdist.py dist/pyscf_agent-*.tar.gz
"""

from __future__ import annotations

import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ('PKG-INFO', 'setup.cfg')
ACCESS_LINK = re.compile(rb'[?&]token=[A-Za-z0-9_-]{16,}')


def untracked_files(archive: Path, root: Path = ROOT) -> list[str]:
    listed = subprocess.run(
        ('git', '-C', str(root), 'ls-files', '-z'), capture_output=True, check=True, text=True,
    ).stdout
    tracked = set(listed.split('\0'))
    with tarfile.open(archive) as bundle:
        names = [item.name.partition('/')[2] for item in bundle.getmembers() if not item.isdir()]
    return sorted(
        name for name in names
        if name not in tracked and name not in GENERATED and '.egg-info/' not in name
    )


def files_with_access_links(archive: Path) -> list[str]:
    """Names only: the token itself must not reach a build log."""
    with tarfile.open(archive) as bundle:
        return sorted(
            item.name.partition('/')[2] for item in bundle.getmembers()
            if item.isfile() and ACCESS_LINK.search(bundle.extractfile(item).read())
        )


def main(arguments: list[str]) -> int:
    if len(arguments) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    archive = Path(arguments[0])
    problems = ['not tracked by Git: ' + name for name in untracked_files(archive)]
    problems += ['contains a Web access link: ' + name for name in files_with_access_links(archive)]
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print('Every file in {0} is tracked by Git, and none contains an access link.'.format(archive.name))
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
