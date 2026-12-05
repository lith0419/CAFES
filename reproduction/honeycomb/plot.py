"""Plot the four honeycomb observables on the sampled Voronoi cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import FuncNorm, Normalize


METRICS = (
    ('Energy per site', (-2, 6)),
    ('Alternating double occupancy', (0, 0.5)),
    ('Nearest-neighbor charge correlation', (-0.25, 0)),
    ('Nearest-neighbor spin correlation', (-0.4, 0)),
)


def _cells(points: np.ndarray) -> list[np.ndarray]:
    polygons = []
    for i, site in enumerate(points):
        boundary = np.array([[1., 0.], [8., 0.], [8., 4.], [1., 4.]])
        for other in np.delete(points, i, axis=0):
            normal = other - site
            offset = (other @ other - site @ site) / 2
            cut = []
            for start, end in zip(boundary, np.roll(boundary, -1, axis=0), strict=True):
                a, b = start @ normal - offset, end @ normal - offset
                if a <= 1e-10:
                    cut.append(start)
                if (a <= 1e-10) != (b <= 1e-10):
                    cut.append(start + (end - start) * a / (a - b))
            boundary = np.asarray(cut)
        polygons.append(boundary)
    return polygons


def _study_data(path: Path, seed: str) -> tuple[np.ndarray, np.ndarray]:
    report = json.loads(path.read_text())
    work_dir = Path(report['work_dir'])
    coordinates, values = [], []
    for case in report['cases']:
        task = case['task_report']
        if task['execution_status'] != 'succeeded':
            raise ValueError(f'{seed} {case["case_id"]} did not converge')
        artifact = next(item for item in task['artifacts'] if item['kind'] == 'dmet_result')
        result = json.loads((work_dir / artifact['path']).read_text())
        if result['reference_density_initialization']['strategy'] != seed:
            raise ValueError(f'{case["case_id"]} used a different reference density seed')
        obs = result['local_observables']
        sites = task['task_spec']['model_hamiltonian']['spec']['sites']
        occupancy = dict(zip(obs['site_ids'], obs['double_occupancy'], strict=True))
        a, b = (np.mean([occupancy[site['id']] for site in sites if site['sublattice'] == group])
                for group in ('a', 'b'))
        alternating = abs(a - b) / 2
        coordinates.append([case['variables']['U'], case['variables']['V']])
        values.append([result['energy_per_site'], alternating,
                       obs['nearest_neighbor_charge_correlation'],
                       obs['nearest_neighbor_spin_correlation']])
    points = np.asarray(coordinates)
    if len(points) == 0 or len(np.unique(points, axis=0)) != len(points):
        raise ValueError(f'{seed} report must contain one result per coordinate')
    return points, np.asarray(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('afm_report', type=Path)
    parser.add_argument('cdw_report', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout='constrained')
    for panels, path, seed, label in zip(axes, (args.afm_report, args.cdw_report), ('af', 'cdw'), ('AFM', 'CDW'), strict=True):
        points, values = _study_data(path, seed)
        polygons = _cells(points)
        for idx, (axis, (title, limits)) in enumerate(zip(panels, METRICS, strict=True)):
            bound = max(map(abs, limits))
            norm = Normalize(-bound, bound) if idx < 2 else FuncNorm(
                (lambda a: np.sign(a) * np.sqrt(abs(a)), lambda a: np.sign(a) * abs(a) ** 2),
                vmin=-bound, vmax=bound,
            )
            collection = PolyCollection(polygons, array=values[:, idx], cmap='RdBu_r', norm=norm,
                                        edgecolors='0.4', linewidths=0.25)
            axis.add_collection(collection)
            axis.set(xlim=(1, 8), ylim=(0, 4), title=f'{label} · {title}', xlabel='U/|t|', ylabel='V/|t|')
            fig.colorbar(collection, ax=axis)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
