"""Run or verify the reduced lutein and honeycomb calculations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from computational_study_agent.application import StudyApplicationService
from pyscf_agent.executors import add_executor_arguments, create_task_executor_from_args
from pyscf_agent.result_quality import evaluate_quality_checks


HERE = Path(__file__).resolve().parent
HONEYCOMB_SEEDS = {'afm': 'af', 'cdw': 'cdw'}


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _near(label: str, value: float, expected: float, tolerance: float) -> str | None:
    if math.isclose(value, expected, rel_tol=0, abs_tol=tolerance):
        return None
    return f'{label} expected {expected:.10f}, got {value:.10f} (absolute tolerance {tolerance:g})'


def _dmet(artifact_root: Path, task: dict) -> dict:
    path = next(item['path'] for item in task['artifacts'] if item['kind'] == 'dmet_result')
    return _read(artifact_root / path)


def check_honeycomb(report: dict, seed: str) -> list[str]:
    reference = _read(HERE / 'honeycomb' / 'round0-reference.json')
    expected = {(case['variables']['U'], case['variables']['V']): case for case in reference[seed]}
    actual = {(case['variables']['U'], case['variables']['V']): case['task_report'] for case in report['cases']}
    if actual.keys() != expected.keys() or len(actual) != len(report['cases']):
        return [f'Honeycomb {seed} did not produce one result at each of the 16 initial coordinates']

    failures = []
    for point, task in actual.items():
        label = f'Honeycomb {seed} (U, V)={point}'
        if task['execution_status'] != 'succeeded':
            failures.append(f'{label} execution status is {task["execution_status"]}')
            continue
        result = _dmet(Path(report['work_dir']), task)
        bath = result['bath']
        if (result['provider'] != 'libdmet2' or result['converged'] is not True
                or not evaluate_quality_checks(result['quality_checks'])['publication_eligible']
                or result['reference_density_initialization']['strategy'] != HONEYCOMB_SEEDS[seed]
                or result['site_count'] != 512 or result['fragment_count'] != 1
                or result['local_observables']['coverage']['rdm2_fragment_count'] != 128
                or bath['construction'] != 'fixed_svd' or bath['embedding_orbital_count'] != 8
                or bath['spin_dimension_diagnostics']['bath_orbital_count'] != 4):
            failures.append(f'{label} did not pass the original convergence and embedding contract')
            continue
        values = {
            'energy_per_site': result['energy_per_site'],
            'mean_double_occupancy': result['local_observables']['mean_double_occupancy'],
        }
        for metric, value in values.items():
            failure = _near(f'{label} {metric}', value, expected[point][metric],
                            reference['absolute_tolerances'][metric])
            if failure:
                failures.append(failure)
    return failures


def lutein_spec() -> dict:
    return _read(HERE / 'lutein' / 'point03-smoke.study-spec.json')


def check_lutein(report: dict) -> list[str]:
    reference = _read(HERE / 'lutein' / 'point03-reference.json')
    if len(report['cases']) != 1:
        return ['Lutein check requires one geometry']
    task = report['cases'][0]['task_report']
    result = task['structured_results']
    if (task['execution_status'] != 'succeeded' or result.get('converged') is not True
            or result.get('solver_converged') is not True or result.get('solver') != 'block2_dmrg'):
        return [f'Lutein point03 did not converge (status {task["execution_status"]})']
    failure = _near('Lutein point03 energy in Ha', result['final_energy'],
                    reference['energy_hartree'], reference['absolute_tolerance_hartree'])
    return [failure] if failure else []


def check_honeycomb_tdl(report: dict) -> list[str]:
    reference = _read(HERE / 'honeycomb' / 'tdl-reference.json')
    expected = {
        (group['U'], group['V'], group['seed'], *case['size']): case
        for group in reference['archived_groups'] for case in group['cases']
    }
    actual = {
        tuple(case['variables'].get(name) for name in ('U', 'V', 'seed', 'Lx', 'Ly')): case['task_report']
        for case in report['cases']
    }
    if actual.keys() != expected.keys() or len(actual) != len(report['cases']):
        return ['The lattice-size Study did not report one result per archived point, seed, and mesh']
    failures = []
    convergence = report.get('lattice_size_convergence') or {}
    measurements = {
        (group['U'], group['V'], group['seed'], row['Lx'], row['Ly']): row
        for group in convergence.get('groups', []) for row in group.get('comparisons', [])
    }
    for key, task in actual.items():
        label = f'KUHF (U, V, seed, Lx, Ly)={key}'
        result = task.get('structured_results') or {}
        target = expected[key]
        if task['execution_status'] != 'succeeded' or result.get('converged') is not True:
            failures.append(f'{label} did not pass the SCF convergence checks')
            continue
        observed = measurements.get(key, {})
        if observed.get('final_state') != target['final_state']:
            failures.append(f'{label} expected final state {target["final_state"]}, got {observed.get("final_state")}')
        for metric, tolerance in reference['verification_tolerances'].items():
            value = (observed.get('values') or {}).get(metric)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                failures.append(f'{label} is missing the numeric result {metric}')
                continue
            failure = _near(f'{label} {metric}', value, target[metric], tolerance)
            if failure:
                failures.append(failure)
    selected = convergence.get('selected_size')
    if selected != reference['expected_common_square']:
        failures.append(f'The common square under the reproduction tolerance must be {reference["expected_common_square"]}, got {selected}')
    report_groups = {(group['U'], group['V'], group['seed']): group for group in convergence.get('groups', [])}
    series_references = {(item['axis'], item['fixed_size']): item['reference_size'] for item in reference['figure_series']}
    for target_group in reference['archived_groups']:
        key = (target_group['U'], target_group['V'], target_group['seed'])
        group = report_groups.get(key, {})
        series = {(item['axis'], item['fixed_size']): item for item in group.get('scan_series', [])}
        if series.keys() != series_references.keys():
            failures.append(f'KUHF (U, V, seed)={key} is missing the archived Figure S5 series')
            continue
        for (axis, fixed), ref_size in series_references.items():
            rows = series[axis, fixed]['comparisons']
            varying_index = 0 if axis == 'Lx' else 1
            sizes = {
                tuple(case['size']) for case in target_group['cases'] if case['size'][1 - varying_index] == fixed
            }
            actual_sizes = {(case['Lx'], case['Ly']) for case in rows}
            label = f'KUHF (U, V, seed)={key}, {axis} series at fixed size {fixed}'
            if series[axis, fixed]['reference_size'] != ref_size or actual_sizes != sizes or len(rows) != len(sizes):
                failures.append(f'{label} has the wrong Figure S5 reference or mesh coverage')
                continue
            for case in rows:
                point = (case['Lx'], case['Ly'])
                target = expected[key + point]['energy_per_site']
                ref = expected[key + tuple(ref_size)]['energy_per_site']
                delta = (case.get('deltas') or {}).get('energy_per_site')
                if not isinstance(delta, (int, float)):
                    failures.append(f'{label}, mesh {point} is missing its energy error')
                    continue
                failure = _near(
                    f'{label}, mesh {point} energy error', delta, abs(target - ref),
                    2 * reference['verification_tolerances']['energy_per_site'],
                )
                if failure:
                    failures.append(failure)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('honeycomb', 'honeycomb-tdl', 'lutein'))
    parser.add_argument('--work-dir', default='runs/reproduction-check')
    parser.add_argument('--report', action='append', type=Path,
                        help='Verify an existing study-report.json. For honeycomb, specify AFM then CDW.')
    add_executor_arguments(parser)
    args = parser.parse_args()
    if args.report:
        expected_count = len(HONEYCOMB_SEEDS) if args.study == 'honeycomb' else 1
        if len(args.report) != expected_count:
            parser.error(f'{args.study} requires {expected_count} report file(s)')
        report_paths = args.report
        reports = [_read(path) for path in report_paths]
    else:
        if args.study == 'honeycomb':
            specs = [_read(HERE / 'honeycomb' / f'{seed}-round0.study-spec.json') for seed in HONEYCOMB_SEEDS]
        elif args.study == 'honeycomb-tdl':
            specs = [_read(HERE / 'honeycomb' / 'tdl.study-spec.json')]
        else:
            specs = [lutein_spec()]
        service = StudyApplicationService(task_executor=create_task_executor_from_args(args))
        reports = [service.run_study(spec, work_dir=args.work_dir, max_case_attempts=1).to_dict() for spec in specs]
        report_paths = [Path(report['work_dir']) / 'study-report.json' for report in reports]
    if args.study == 'honeycomb':
        failures = [error for seed, report in zip(HONEYCOMB_SEEDS, reports, strict=True)
                    for error in check_honeycomb(report, seed)]
    elif args.study == 'honeycomb-tdl':
        failures = check_honeycomb_tdl(reports[0])
    else:
        failures = check_lutein(reports[0])
    for path in report_paths:
        print(f'Study report {path}')
    for error in failures:
        print(error)
    if not failures:
        if args.study == 'honeycomb-tdl':
            lx, ly = reports[0]['lattice_size_convergence']['selected_size']
            print(f'Selected common square: {lx}×{ly}')
        print(f'All {args.study} numerical checks passed.')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
