"""Install source-checkout examples as ordinary saved Studies."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

from pyscf_agent.paths import resolve_work_dir
from ..example_storage import materialize_study


def _find_examples_root(start=None):
    """Return the examples directory of the source checkout around ``start``.

    An installed package can run inside a source checkout, also from one of
    its subdirectories (for example ``workshop/``), so the current directory
    and its parents are searched before the package's own checkout.
    """
    here = Path.cwd() if start is None else Path(start)
    package_root = Path(__file__).resolve().parents[2] / 'examples'
    for root in [*(directory / 'examples' for directory in (here, *here.parents)), package_root]:
        if (root / 'manifest.json').is_file():
            return root
    return package_root


EXAMPLES_ROOT = _find_examples_root()


def list_examples(self):
    manifest = EXAMPLES_ROOT / 'manifest.json'
    if not manifest.is_file():
        return []
    return [{key: item[key] for key in ('study_id', 'name', 'cases')}
            for item in json.loads(manifest.read_text())['studies']]


def import_example(self, study_id: str, *, work_dir=None):
    items = {item['study_id']: item for item in self.list_examples()}
    if study_id not in items or Path(study_id).name != study_id or study_id in ('.', '..'):
        raise ValueError('Unknown bundled example')
    root = resolve_work_dir(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / study_id
    if destination.is_symlink():
        raise ValueError('Example destination must not be a symbolic link')
    source = (EXAMPLES_ROOT / 'studies' / study_id).resolve()
    source.relative_to((EXAMPLES_ROOT / 'studies').resolve())
    # Bundled specs are recipes; presentation defaults and derived cells come
    # from today's renderer and the imported numerical results.
    specs = []
    for path in sorted((source / 'postprocessing').glob('*.spec.json')):
        spec = json.loads(path.read_text())
        specs.append({key: value for key, value in spec.items()
                      if key not in ('style', 'figure_size', 'dpi', 'local_cells')})
    if not specs:
        raise ValueError('Example has no plot recipes')
    if destination.exists():
        marker = destination / 'example-origin.json'
        if not marker.is_file() or json.loads(marker.read_text()).get('study_id') != study_id:
            raise ValueError('An unrelated Study already uses this ID; choose another work directory')
        # Render completely before replacing any existing figure or report.
        with tempfile.TemporaryDirectory(prefix='.example-render-', dir=root) as temporary:
            staged = Path(temporary)
            report = json.loads((destination / 'study-report.json').read_text())
            report = _generate_figures(self, report, specs, staged, destination)
            files = list((staged / 'postprocessing').iterdir())
            target = destination / 'postprocessing'
            target.resolve().relative_to(destination.resolve())
            target.mkdir(exist_ok=True)
            for path in files:
                path.replace(target / path.name)
            report_path = staged / 'study-report.json'
            report_path.write_text(json.dumps(report, indent=2) + '\n')
            report_path.replace(destination / 'study-report.json')
    else:
        with tempfile.TemporaryDirectory(prefix='.example-import-', dir=root) as temporary:
            staged = Path(temporary) / study_id
            shutil.copytree(source, staged, ignore=lambda directory, names: (
                ['postprocessing'] if Path(directory) == source else []))
            materialize_study(staged)
            report_path = staged / 'study-report.json'
            report = json.loads(report_path.read_text())
            plan = json.loads((staged / 'study-plan.json').read_text())
            if report['study_id'] != study_id or plan['study_id'] != study_id:
                raise ValueError('Example files belong to a different Study')
            report = _generate_figures(self, report, specs, staged, destination)
            report_path.write_text(json.dumps(report, indent=2) + '\n')
            (staged / 'example-origin.json').write_text(json.dumps(items[study_id], indent=2) + '\n')
            staged.rename(destination)
    return {'study_id': study_id, 'work_dir': str(root), 'execution_target': 'local'}


def _generate_figures(service, report, specs, staged, destination):
    result = service.run_postprocessing(dict(report, work_dir=str(staged)), specs=specs, actions=[])
    if result.get('status') != 'succeeded' or len(result.get('plots', [])) != len(specs):
        raise ValueError('Example figure generation failed; no saved images were substituted')
    report['work_dir'] = str(destination)
    report['artifacts'] = _merge_items(report.get('artifacts', []), result['artifacts'], 'path')
    previous = report.get('postprocessing') or {}
    # Keep user-created outputs and action records when refreshing example plots.
    report['postprocessing'] = dict(previous, **result)
    for key, identity in (('artifacts', 'path'), ('plot_specs', 'output')):
        report['postprocessing'][key] = _merge_items(previous.get(key, []), result[key], identity)
    outputs = {item['spec']['output'] for item in result['plots']}
    report['postprocessing']['plots'] = [item for item in previous.get('plots', [])
                                        if item['spec']['output'] not in outputs] + result['plots']
    report['postprocessing']['actions'] = previous.get('actions', [])
    return report


def _merge_items(previous, generated, identity):
    replaced = {item[identity] for item in generated}
    return [item for item in previous if item[identity] not in replaced] + generated
