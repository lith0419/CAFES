"""Run workshop notebooks and save copies with their outputs in executed/.

Run from this folder, after editing a notebook:

    OMP_NUM_THREADS=1 python execute_notebooks.py 02_cafes_adaptive_scan.ipynb

The link of start_web_ui() gives access to a running server, so it is removed
from the saved copies.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

ACCESS_LINK = re.compile(r'[?&]token=[A-Za-z0-9_-]{16,}')
REMOVED = 'The link to the Web interface appears here when you run this cell yourself.'


def remove_access_links(notebook: dict) -> int:
    """Replace every output that contains an access link; return how many there were."""
    removed = 0
    for cell in notebook['cells']:
        for output in cell.get('outputs', []):
            if ACCESS_LINK.search(json.dumps(output)):
                output.clear()
                output.update(name='stdout', output_type='stream', text=REMOVED + '\n')
                removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('notebooks', nargs='+', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'executed')
    arguments = parser.parse_args()

    import nbformat
    from nbclient import NotebookClient

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for path in arguments.notebooks:
        notebook = nbformat.read(path, as_version=4)
        started = time.monotonic()
        NotebookClient(
            notebook, timeout=1800, kernel_name='python3', resources={'metadata': {'path': str(path.resolve().parent)}},
        ).execute()
        remove_access_links(notebook)
        nbformat.write(notebook, arguments.output_dir / path.name)
        print('{0}: {1:.0f} s'.format(path.name, time.monotonic() - started), flush=True)


if __name__ == '__main__':
    main()
