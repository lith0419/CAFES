"""Materialize the publication's recorded lutein tasks as runnable StudySpecs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath

from computational_study_agent.example_storage import read_example_json
from pyscf_agent.providers.block2.checkpoint import is_rebuildable_environment_file


EXAMPLES = Path(__file__).resolve().parents[2] / 'examples' / 'studies'
SOURCE_PREFIX = 'source://cluster/'


def _archive_path(reference: str, archive: Path) -> Path:
    relative = PurePosixPath(reference.removeprefix(SOURCE_PREFIX))
    if not reference.startswith(SOURCE_PREFIX) or relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Invalid checkpoint reference {reference}')
    return archive.joinpath(*relative.parts)


def _checkpoint_manifest(reference: str, archive: Path, output: Path, *, require_mps: bool) -> Path:
    path = _archive_path(reference, archive)
    manifest = json.loads(path.read_text())
    scratch = manifest['scratch_directory']
    if scratch.startswith(SOURCE_PREFIX):
        manifest['scratch_directory'] = str(_archive_path(scratch, archive))
    else:
        _, marker, tail = scratch.partition('/benchmarks/')
        if not marker:
            raise ValueError(f'Expected a benchmark checkpoint directory in {path}')
        manifest['scratch_directory'] = str(archive / 'benchmarks' / tail)
    scratch_path = Path(manifest['scratch_directory'])
    required_files = [manifest['orbital_context']['orbital_file']['relative_path']]
    if require_mps:
        checkpoints = [entry['relative_path'] for entry in manifest['files']
                       if not is_rebuildable_environment_file(entry['relative_path'])]
        if not checkpoints:
            raise ValueError(f'Missing MPS checkpoint entries in {path}')
        required_files.extend(checkpoints)
    for name in required_files:
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Unexpected checkpoint path {name} in {path}')
        checkpoint_file = scratch_path.joinpath(*relative.parts)
        if not checkpoint_file.is_file():
            raise FileNotFoundError(checkpoint_file)
    output.write_text(json.dumps(manifest, indent=2) + '\n')
    return output


def stages() -> list[tuple[str, list[dict]]]:
    gs, sa4 = (
        read_example_json(EXAMPLES / f'example-lutein-{kind}' / 'study-plan.json')['cases']
        for kind in ('gs', 'sa4')
    )
    result = [('gs', gs)]
    completed: set[int] = set()
    while sa4:
        ready = []
        for row in sa4:
            options = row['request']['solver']['options']
            if 'restart_manifest' not in options or options['restart_provenance']['source_geometry_index'] in completed:
                ready.append(row)
        if not ready:
            raise ValueError('Archived SA4 continuation contains an unsatisfied dependency')
        result.append((f'sa4-{len(result)}', ready))
        completed.update(int(row['case_id'].removeprefix('point')) for row in ready)
        sa4 = [row for row in sa4 if row not in ready]
    return result


def prepare(archive: Path, output: Path, *, check_files: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    spec_paths = []
    source_paths: set[str] = set()
    for stage, rows in stages():
        cases = []
        for row in rows:
            label = row['case_id']
            request = row['request']
            options = request['solver']['options']
            for key in ('orbital_restart_manifest', 'restart_manifest'):
                if key not in options:
                    continue
                source = options[key]
                source_paths.add(source)
                path = _archive_path(source, archive)
                if check_files:
                    path = _checkpoint_manifest(
                        source, archive, output / f'{stage}-{label}-{key}.json',
                        require_mps=key == 'restart_manifest',
                    )
                options[key] = str(path)
            density = request['initial_state']['source_artifact']
            source_paths.add(density['path'])
            path = _archive_path(density['path'], archive)
            if check_files and not path.is_file():
                raise FileNotFoundError(path)
            density['path'] = str(path)
            cases.append({'label': label, 'variables': row['variables'], 'request_updates': request})
        payload = {
            'schema': 'pyscf-agent.study-spec.v1',
            'name': f'lutein-{stage}',
            'objective': 'Recompute the archived lutein energy curve using its recorded initial states.',
            'system_type': 'molecular',
            'base_task': {},
            'case_design': {'mode': 'cases', 'cases': cases},
            'observables': ['energy'],
            'comparison': {'x_axis': 'BLA', 'y_axis': 'energy'},
            'resource_policy': {'approved': True},
        }
        path = output / f'{stage}.study-spec.json'
        path.write_text(json.dumps(payload, indent=2) + '\n')
        spec_paths.append(path)
    (output / 'required-checkpoints.txt').write_text('\n'.join(sorted(source_paths)) + '\n')
    (output / 'study-specs.txt').write_text('\n'.join(map(str, spec_paths)) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--inventory-only', action='store_true', help='List required checkpoints without opening the archive')
    args = parser.parse_args()
    prepare(args.archive_root.resolve(), args.output.resolve(), check_files=not args.inventory_only)


if __name__ == '__main__':
    main()
