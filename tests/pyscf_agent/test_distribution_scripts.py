from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path


class DistributionScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).resolve().parents[2]

    def test_shell_scripts_have_valid_syntax(self):
        for relative_path in (
            'clean.sh',
            'distribution/package.sh',
            'distribution/offline/install.sh',
            'distribution/offline/generate-locks.sh',
            'distribution/offline/package.sh',
        ):
            path = self.repo_root / relative_path
            result = subprocess.run(
                ('bash', '-n', str(path)),
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(os.access(path, os.X_OK))

    def test_clean_script_separates_generated_and_user_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'clean.sh'
            script.write_bytes((self.repo_root / 'clean.sh').read_bytes())
            script.chmod(0o755)

            for path in (
                root / 'build',
                root / 'dist',
                root / 'package.egg-info',
                root / 'module' / '__pycache__',
                root / 'runs',
                root / '.venv',
                root / 'agent_knowledge' / 'node_modules',
                root / 'agent_knowledge' / 'wiki',
                root / 'block2-scratch',
                root / '.pyscf-agent',
            ):
                path.mkdir(parents=True, exist_ok=True)
            (root / '.pyscf-agent' / 'remote.ini').write_text(
                '[remote]\n', encoding='utf-8'
            )

            preview = subprocess.run(
                (str(script), '--check'), capture_output=True, text=True, check=False,
            )
            self.assertEqual(preview.returncode, 1, preview.stderr)
            self.assertIn('  - build', preview.stdout)
            self.assertNotIn('  - dist', preview.stdout)
            self.assertTrue((root / 'build').is_dir())

            result = subprocess.run(
                (str(script), '--yes'),
                cwd=str(root),
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((root / 'build').exists())
            self.assertTrue((root / 'dist').is_dir())
            self.assertTrue((root / 'agent_knowledge' / 'wiki').is_dir())
            self.assertTrue((root / 'block2-scratch').is_dir())
            self.assertFalse((root / 'package.egg-info').exists())
            self.assertFalse((root / 'module' / '__pycache__').exists())
            self.assertTrue((root / 'runs').is_dir())
            self.assertTrue((root / '.venv').is_dir())
            self.assertTrue((root / 'agent_knowledge' / 'node_modules').is_dir())
            self.assertTrue((root / '.pyscf-agent' / 'remote.ini').is_file())

            result = subprocess.run(
                (str(script), '--yes', '--all', '--runs', '--dist', '--wiki', '--scratch'),
                cwd=str(root),
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((root / 'runs').exists())
            self.assertFalse((root / 'dist').exists())
            self.assertFalse((root / 'agent_knowledge' / 'wiki').exists())
            self.assertFalse((root / 'block2-scratch').exists())
            self.assertFalse((root / '.venv').exists())
            self.assertFalse((root / 'agent_knowledge' / 'node_modules').exists())
            self.assertTrue((root / '.pyscf-agent' / 'remote.ini').is_file())

    def test_clean_refuses_to_delete_git_backups_before_any_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'clean.sh'
            script.write_bytes((self.repo_root / 'clean.sh').read_bytes())
            backup = root / 'runs' / 'history' / 'before.bundle'
            backup.parent.mkdir(parents=True)
            backup.write_bytes(b'backup evidence')
            (root / 'build').mkdir()
            result = subprocess.run(
                ('bash', str(script), '--yes', '--runs'),
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('Git bundle backup exists', result.stderr)
            self.assertEqual(backup.read_bytes(), b'backup evidence')
            self.assertTrue((root / 'build').is_dir())

    def test_pypi_description_links_are_pinned_to_this_release_tag(self):
        import re
        version = re.search(r'(?m)^version = "([^"]+)"$',
                            (self.repo_root / 'pyproject.toml').read_text(encoding='utf-8')).group(1)
        description = (self.repo_root / 'docs' / 'pypi-description.md').read_text(encoding='utf-8')
        tags = set(re.findall(r'github\.com/lith0419/CAFES/(?:blob|tree)/([^/)\s]+)/', description))
        self.assertEqual(tags, {'v' + version})
        # PyPI cannot resolve repository-relative links.
        self.assertNotRegex(description, r'\]\((?!https?://|#)[^)]+\)')

    def test_both_pypi_names_install_the_same_release(self):
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        main, alias = (
            tomllib.loads((self.repo_root / path / 'pyproject.toml').read_text(encoding='utf-8'))['project']
            for path in ('.', 'distribution/cafes')
        )
        for field in ('version', 'description', 'requires-python', 'license', 'authors', 'urls'):
            self.assertEqual(alias[field], main[field], field)
        self.assertEqual(alias['dependencies'], ['pyscf-agent==' + main['version']])
        self.assertEqual(alias['optional-dependencies'], {
            extra: ['pyscf-agent[{0}]=={1}'.format(extra, main['version'])]
            for extra in main['optional-dependencies'] if extra != 'dev'
        })
        self.assertNotIn('scripts', alias)

    def test_sdist_carries_the_files_its_tests_read(self):
        manifest = (self.repo_root / 'MANIFEST.in').read_text(encoding='utf-8')
        grafted = {line.split()[1] for line in manifest.splitlines() if line.startswith('graft ')}
        for directory in ('agent_knowledge', 'config', 'distribution', 'docs', 'examples',
                          'plugins', 'reproduction', 'tests', 'tools', 'workshop'):
            self.assertIn(directory, grafted)
        self.assertRegex(manifest, r'(?m)^include .*\bclean\.sh\b')
        for generated in ('agent_knowledge/wiki', 'agent_knowledge/.llmwiki/review-export'):
            self.assertIn('prune ' + generated, manifest)

    def test_in_place_builds_require_the_build_backend_setuptools(self):
        # Editable and --no-build-isolation installs build with the
        # environment's setuptools, so the source-checkout environment must
        # ask for at least the version the build backend needs.
        import re
        from pyscf_agent.configure import PIP_PACKAGES

        metadata = (self.repo_root / 'pyproject.toml').read_text(encoding='utf-8')
        required = re.search(r'requires = \[[^\]]*"(setuptools>=[0-9.]+)"', metadata).group(1)
        self.assertIn(required, PIP_PACKAGES)
        conda = (self.repo_root / 'config' / 'environments' / 'conda.yml').read_text(encoding='utf-8')
        self.assertIn('"{0}"'.format(required), conda)
        # A development install (.[dev]) must be able to build and verify.
        dev = re.search(r'(?ms)^dev = \[(.*?)^\]', metadata).group(1)
        for requirement in ('"{0}"'.format(required), '"wheel"', '"build>=1.2,<2"'):
            self.assertIn(requirement, dev)

    def test_every_file_states_the_release_version(self):
        path = self.repo_root / 'distribution' / 'set_version.py'
        spec = importlib.util.spec_from_file_location('set_version', path)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        version = script.current_version()
        self.assertEqual(script.files_without(version), [])
        self.assertIn('pyscf-agent==' + version,
                      (self.repo_root / 'workshop' / 'requirements.txt').read_text(encoding='utf-8').splitlines())
        # An update must not rewrite which versions had a problem.
        known_issues = (self.repo_root / 'workshop' / 'README.md').read_text(encoding='utf-8').split('## Known issues')[1]
        self.assertNotIn(version.split('rc')[0], known_issues)
        # A final release is not the start of its candidates or of 0.3.10.
        whole = script._whole('0.3.1')
        self.assertEqual(whole.sub('0.3.2', 'v0.3.1 0.3.1rc6 0.3.10 1.0.3.1 x-0.3.1-py3.'),
                         'v0.3.2 0.3.1rc6 0.3.10 1.0.3.1 x-0.3.2-py3.')

    def test_release_metadata_has_one_core_langgraph_contract(self):
        metadata = (self.repo_root / 'pyproject.toml').read_text(encoding='utf-8')

        # A final release or a PEP 440 pre-release (a, b, rc) of one.
        self.assertRegex(metadata, r'(?m)^version = "[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?"$')
        self.assertIn('requires-python = ">=3.10"', metadata)
        self.assertIn('"pyscf>=2.13,<2.14"', metadata)
        self.assertEqual(metadata.count('"langgraph>=0.6.11,<1.0"'), 1)
        self.assertIn('embedding-runtime = [', metadata)
        self.assertIn('dmft-runtime = [', metadata)
        self.assertIn(
            'pyscf-agent-configure = "pyscf_agent.configure:main"',
            metadata,
        )

    def test_supported_python_offline_dependencies_are_fully_pinned(self):
        offline_root = self.repo_root / 'distribution' / 'offline'
        for compact in ('310', '311', '312', '313', '314'):
            with self.subTest(python=compact):
                lock = (
                    offline_root / f'requirements-linux-x86_64-py{compact}.lock'
                ).read_text(encoding='utf-8')
                requirements = [
                    line.strip()
                    for line in lock.splitlines()
                    if line.strip() and not line.lstrip().startswith('#')
                ]
                self.assertTrue(
                    any(line.startswith('pyscf==2.13.') for line in requirements)
                )
                self.assertTrue(all(line.count('==') == 1 for line in requirements))
                self.assertEqual(
                    any(line.startswith('exceptiongroup==') for line in requirements),
                    compact == '310',
                )

        py314 = (
            offline_root / 'requirements-linux-x86_64-py314.lock'
        ).read_text(encoding='utf-8')
        self.assertIn('glibc 2.28+', py314)
        self.assertFalse(
            (offline_root / 'requirements-linux-x86_64-py315.lock').exists()
        )

    def test_offline_bundle_rejects_unreleased_python_target(self):
        result = subprocess.run(
            (
                str(self.repo_root / 'distribution' / 'offline' / 'package.sh'),
                '--python-version',
                '3.15',
            ),
            cwd=str(self.repo_root),
            capture_output=True,
            check=False,
            text=True,
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn('between 3.10 and 3.14', result.stderr)

    def test_source_snapshot_excludes_local_numerical_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'distribution' / 'package.sh'
            script.parent.mkdir()
            script.write_bytes((self.repo_root / 'distribution' / 'package.sh').read_bytes())
            (script.parent / 'check_optional_payloads.py').write_bytes(
                (self.repo_root / 'distribution' / 'check_optional_payloads.py').read_bytes()
            )
            (root / 'pyproject.toml').write_text('version = "0.0.0"\n')
            excluded = (
                'datasets/QM9_CCSD_upload/dataset.h5',
                'datasets/QM9_CCSD_upload_5shards/part-001.h5',
                'datasets/qm9-ccsd500-v2-dict/dataset.h5',
                'docs/si/honeycomb-current/support/server-snapshot.json',
                'docs/si/honeycomb-current/table.csv',
                'manuscript/correlation-policy-si.tex',
                'manuscript/lutein-si/lutein-si.tex',
                'docs/si/another-study/table.csv',
                'workshop/llm.env', 'config/.pyscf-agent/remote.ini', 'config/server-slurm.ini',
                'workshop/runs/study/job-handle.json', 'workshop/.venv/pyvenv.cfg',
                'workshop/my-environment/pyvenv.cfg', 'workshop/output/plot.png', 'output/plot.png',
                'agent_knowledge/.llmwiki/embeddings.json', 'agent_knowledge/.llmwiki/eval/history.jsonl',
                'remote-check-job.json',
            )
            retained = ('datasets/reference/README.md', 'docs/reference/table.csv',
                        'pyscf_agent/resources/templates/llm.env')
            for name in (*excluded, *retained):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('fixture\n')
            result = subprocess.run(
                ('bash', str(script), '--name', 'test-snapshot'),
                cwd=root, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with tarfile.open(root / 'dist' / 'test-snapshot.tar.gz', 'r:gz') as bundle:
                names = set(bundle.getnames())
            for name in excluded:
                self.assertNotIn('test-snapshot/' + name, names)
                self.assertTrue((root / name).exists())
            for name in retained:
                self.assertIn('test-snapshot/' + name, names)

    def test_access_links_reach_neither_saved_notebooks_nor_archives(self):
        def load(relative):
            spec = importlib.util.spec_from_file_location(Path(relative).stem, self.repo_root / relative)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        link = {'output_type': 'display_data', 'metadata': {},
                'data': {'text/html': ['<a href="http://127.0.0.1:1/?tok' + 'en=' + 'x' * 43 + '">open</a>']}}
        notebook = {'cells': [{'cell_type': 'markdown'}, {'cell_type': 'code', 'outputs': [{'text': 'kept'}, link]}]}
        check = load('distribution/check_sdist.py')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for expected in (['a.ipynb'], []):
                (root / 'a.ipynb').write_text(json.dumps(notebook), encoding='utf-8')
                with tarfile.open(root / 'x.tar.gz', 'w:gz') as bundle:
                    bundle.add(root / 'a.ipynb', 'x/a.ipynb')
                self.assertEqual(check.files_with_access_links(root / 'x.tar.gz'), expected)
                load('workshop/execute_notebooks.py').remove_access_links(notebook)
        self.assertEqual(notebook['cells'][1]['outputs'][0], {'text': 'kept'})

    def test_distribution_archive_is_clean_and_self_configuring(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                (
                    str(self.repo_root / 'distribution' / 'package.sh'),
                    '--output-dir',
                    directory,
                    '--name',
                    'pyscf-agent-test',
                ),
                cwd=str(self.repo_root),
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            archive = Path(directory) / 'pyscf-agent-test.tar.gz'
            checksum = archive.with_suffix(archive.suffix + '.sha256')
            self.assertTrue(archive.is_file())
            self.assertTrue(checksum.is_file())
            with tarfile.open(archive, mode='r:gz') as bundle:
                names = bundle.getnames()

            required = {
                'pyscf-agent-test/README.md',
                'pyscf-agent-test/pyscf_agent/configure.py',
                'pyscf-agent-test/config/environments/conda.yml',
                'pyscf-agent-test/pyscf_agent/resources/templates/llm.env',
                'pyscf-agent-test/pyscf_agent/resources/templates/remote.ini',
                'pyscf-agent-test/pyscf_agent/resources/templates/server-slurm.ini',
                'pyscf-agent-test/distribution/package.sh',
                'pyscf-agent-test/distribution/offline/install.sh',
                'pyscf-agent-test/distribution/offline/package.sh',
                'pyscf-agent-test/distribution/offline/generate-locks.sh',
                'pyscf-agent-test/distribution/offline/requirements-linux-x86_64.in',
                'pyscf-agent-test/computational_study_agent/knowledge/curated_wiki.json',
                'pyscf-agent-test/pyscf_agent/benchmarks/data/n2_contextual_vqe_comparison.tsv',
                'pyscf-agent-test/DISTRIBUTION_MANIFEST.txt',
            }
            required.update({
                f'pyscf-agent-test/distribution/offline/requirements-linux-x86_64-py{compact}.lock'
                for compact in ('310', '311', '312', '313', '314')
            })
            self.assertTrue(required.issubset(names))
            self.assertFalse(any('/runs/' in name for name in names))
            self.assertFalse(any('/.git/' in name for name in names))
            self.assertFalse(any('/.pyscf-agent/' in name for name in names))
            self.assertFalse(any('/__pycache__/' in name for name in names))
            self.assertFalse(any('/._' in name for name in names))
            self.assertNotIn('pyscf-agent-test/llm.env', names)

            expected = checksum.read_text(encoding='utf-8').split()[0]
            actual = hashlib.sha256(archive.read_bytes()).hexdigest()
            self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
