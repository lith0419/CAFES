"""Plot the state-specific and state-averaged lutein curves from Study reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from computational_study_agent.example_storage import read_example_json


HARTREE_TO_EV = 27.211386245988
LABELS = ('GS', 'S0', 'S1', 'S2', 'S3')


def _energies(reports: list[dict]) -> dict[float, dict[str, float]]:
    energies: dict[float, dict[str, float]] = {}
    for report in reports:
        for case in report['cases']:
            task = case['task_report']
            label = case['label']
            result = task['structured_results']
            if task['execution_status'] != 'succeeded':
                raise ValueError(f'{report["name"]} {label} has no successful result')
            roots = result.get('state_energies') or [result['final_energy']]
            labels = ('GS',) if len(roots) == 1 else LABELS[1:]
            row = energies.setdefault(float(case['variables']['BLA']), {})
            if len(roots) not in (1, 4) or row.keys() & set(labels):
                raise ValueError(f'Unexpected roots or duplicate results for {label}')
            row.update(zip(labels, (float(root) for root in roots), strict=True))
    if len(energies) != 23 or any(set(row) != set(LABELS) for row in energies.values()):
        raise ValueError('Expected GS and S0–S3 energies at all 23 geometries')
    return energies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    data = _energies([read_example_json(path) for path in args.reports])
    b_values = sorted(data)
    reference_bla = min(b_values, key=lambda x: abs(x - 0.096))
    reference_energy = data[reference_bla]['S0']
    args.output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    with (args.output / 'lutein-energy.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['BLA_angstrom', *(f'{label}_eV' for label in LABELS)])
        values = [[(data[b][label] - reference_energy) * HARTREE_TO_EV for label in LABELS] for b in b_values]
        writer.writerows([b, *row] for b, row in zip(b_values, values, strict=True))
    for label, series in zip(LABELS, zip(*values), strict=True):
        ax.plot(b_values, series, label=label, marker='.', markersize=4)
    ax.set(xlabel='BLA (Å)', ylabel='Energy relative to SA4 S0 at point16 (eV)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / 'lutein-energy.png', dpi=180)
    plt.close(fig)
    print(json.dumps({'reference_BLA_angstrom': reference_bla, 'reference_Ha': reference_energy}))


if __name__ == '__main__':
    main()
