from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / 'distribution' / 'check_optional_payloads.py'
spec = importlib.util.spec_from_file_location('distribution_payload_policy', GUARD)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


def wheel_bytes(name='example', members=None, requires=()):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        archive.writestr('example-1.dist-info/METADATA',
                         'Metadata-Version: 2.1\nName: ' + name + '\nVersion: 1\n'
                         + ''.join('Requires-Dist: ' + value + '\n' for value in requires))
        for path, data in (members or {}).items():
            archive.writestr(path, data)
    return stream.getvalue()


def write_tar(path, members):
    with tarfile.open(path, 'w:gz') as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


class DistributionPayloadPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def copy_script(self, relative):
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
        return target

    def stage_source(self):
        self.copy_script('distribution/package.sh')
        self.copy_script('distribution/check_optional_payloads.py')
        (self.root / 'pyproject.toml').write_text('[project]\nname="pyscf-agent"\nversion = "0.0.0"\n')
        retained = ('pyscf_agent/providers/libdmet/adapter.py',
                    'pyscf_agent/providers/libdmet2/adapter.py',
                    'docs/guides/libdmet2.md', 'examples/libdmet2_honeycomb_uv.json',
                    'tools/package_libdmet2_namespace.py')
        # Internal records are excluded from public source snapshots.
        internal = ('reports/verification/libdmet2-2026-10-22/summary.json',
                    'docs/development/2026-10-22-libdmet2-notes.md')
        for relative in retained + internal:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('# CAFES-owned fixture\n')
        return retained

    def package_source(self):
        return subprocess.run(
            ('bash', str(self.root / 'distribution/package.sh'), '--name', 'custom-snapshot'),
            env={**os.environ, 'PYTHON': sys.executable}, capture_output=True, text=True, timeout=30,
        )

    def test_snapshot_excludes_local_data_and_runtimes_but_keeps_adapters(self):
        retained = self.stage_source()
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
        public_files = ('datasets/reference/README.md', 'docs/reference/table.csv',
                        'pyscf_agent/resources/templates/llm.env')
        for name in (*excluded, *public_files):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture\n')
        local_wheel = self.root / 'dist' / 'libdmet2' / 'cafes_libdmet2-1-py3-none-any.whl'
        local_wheel.parent.mkdir(parents=True)
        local_wheel.write_bytes(wheel_bytes('cafes-libdmet2'))
        before = local_wheel.read_bytes()
        result = self.package_source()
        self.assertEqual(result.returncode, 0, result.stderr)
        archive = self.root / 'dist' / 'custom-snapshot.tar.gz'
        policy.check_path(archive)
        with tarfile.open(archive) as bundle:
            names = bundle.getnames()
        for relative in retained + public_files:
            self.assertIn('custom-snapshot/' + relative, names)
        for relative in excluded:
            with self.subTest(path=relative):
                self.assertNotIn('custom-snapshot/' + relative, names)
                self.assertTrue((self.root / relative).exists())
        self.assertFalse(any('/dist/' in name for name in names))
        self.assertFalse(any(name.startswith(('custom-snapshot/reports', 'custom-snapshot/docs/development'))
                             for name in names))
        self.assertEqual(local_wheel.read_bytes(), before)

    def test_vendored_source_aborts_before_archive_and_preserves_source(self):
        self.stage_source()
        upstream = self.root / 'vendor' / 'libdmet2-main' / 'libdmet' / '__init__.py'
        upstream.parent.mkdir(parents=True)
        upstream.write_text('upstream fixture\n')
        result = self.package_source()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('optional runtime path', result.stderr)
        self.assertFalse((self.root / 'dist' / 'custom-snapshot.tar.gz').exists())
        self.assertEqual(upstream.read_text(), 'upstream fixture\n')

    def test_wheel_policy_checks_distribution_names_and_embedded_runtime_members(self):
        path = self.root / 'renamed.whl'
        for name in ('cafes-libdmet2', 'cafes_libdmet2', 'LIBDMET', 'libdmet2', 'libdmet-preview'):
            with self.subTest(name=name):
                path.write_bytes(wheel_bytes(name))
                with self.assertRaisesRegex(policy.DistributionPolicyError, 'runtime distribution'):
                    policy.check_path(path)
        path = self.root / 'pyscf_agent-1-py3-none-any.whl'
        for member in ('libdmet/__init__.py', 'libdmet2/routine/rdmet.py',
                       'pyscf_agent/providers/libdmet2/libdmet2/__init__.py',
                       'pyscf_agent/providers/libdmet2/_namespace_manifest.json'):
            with self.subTest(member=member):
                path.write_bytes(wheel_bytes('pyscf-agent', {member: b'fixture'}))
                with self.assertRaises(policy.DistributionPolicyError):
                    policy.check_path(path)

    def test_nested_renamed_archive_is_checked(self):
        path = self.root / 'source.tar.gz'
        write_tar(path, {'custom/vendor/renamed.whl': wheel_bytes('cafes-libdmet2')})
        with self.assertRaisesRegex(policy.DistributionPolicyError, 'runtime distribution'):
            policy.check_path(path)
        write_tar(path, {'custom/elsewhere/libdmet/routine/rdmet.py': b'fixture'})
        with self.assertRaisesRegex(policy.DistributionPolicyError, 'runtime path'):
            policy.check_path(path)

    def test_harmless_report_directory_does_not_hide_runtime(self):
        report = self.root / 'reports/libdmet2-report'
        report.mkdir(parents=True)
        (report / 'summary.json').write_text('{}\n')
        policy.check_path(self.root)
        (report / 'renamed.whl').write_bytes(wheel_bytes('cafes-libdmet2'))
        with self.assertRaisesRegex(policy.DistributionPolicyError, 'runtime distribution'):
            policy.check_path(self.root)

    def test_cafes_wheel_and_sdist_keep_adapters(self):
        members = {'pyscf_agent/providers/libdmet/__init__.py': b'',
                   'pyscf_agent/providers/libdmet2/model_adapter.py': b'',
                   'pyscf_agent/web_assets/assistant-results.js': b''}
        path = self.root / 'pyscf_agent-1-py3-none-any.whl'
        path.write_bytes(wheel_bytes('pyscf-agent', members, ('pyscf>=2.13',)))
        policy.check_path(path)
        archive = self.root / 'source.tar.gz'
        write_tar(archive, {'custom/' + name: value for name, value in members.items()})
        policy.check_path(archive)

    def test_optional_requirements_rejected_before_resolution(self):
        path = self.root / 'requirements.lock'
        for requirement in ('cafes-libdmet2==0.5', 'libdmet2[extra]>=0.5',
                            'LIBDMET_preview @ https://example.test/pkg.whl',
                            '-e git+https://example.test/zhcui/libdmet2.git',
                            './local/cafes_libdmet2-0.5-py3-none-any.whl'):
            with self.subTest(requirement=requirement):
                path.write_text(requirement + '\n')
                with self.assertRaises(policy.DistributionPolicyError):
                    policy.check_requirements(path)
        path.write_text('# libdmet2 remains optional\npyscf==2.13.0\n')
        policy.check_requirements(path)

    def test_metadata_cannot_add_automatic_optional_dependency(self):
        path = self.root / 'pyscf_agent-1-py3-none-any.whl'
        path.write_bytes(wheel_bytes('pyscf-agent', requires=('cafes-libdmet2>=0.5',)))
        with self.assertRaisesRegex(policy.DistributionPolicyError, 'automatic optional runtime dependency'):
            policy.check_path(path)
        metadata = self.root / 'pyproject.toml'
        metadata.write_text('[project]\ndependencies = ["libdmet2>=0.5"]\n')
        with self.assertRaisesRegex(policy.DistributionPolicyError, 'package declaration'):
            policy.check_path(metadata)
        metadata.write_text('[project]\nname = "pyscf-agent"\ndescription = "libdmet2 integration support"\n')
        policy.check_path(metadata)

    def test_existing_release_inputs_have_no_optional_dependencies(self):
        policy.check_path(ROOT / 'pyproject.toml')
        policy.check_requirements(ROOT / 'distribution/offline/requirements-linux-x86_64.in')
        for lock in (ROOT / 'distribution/offline').glob('*.lock'):
            policy.check_requirements(lock)

    def test_offline_packager_rejects_lock_before_build_or_download(self):
        for relative in ('distribution/offline/package.sh', 'distribution/check_optional_payloads.py',
                         'distribution/package.sh', 'distribution/offline/install.sh',
                         'distribution/offline/generate-locks.sh', 'distribution/offline/requirements-linux-x86_64.in',
                         'distribution/offline/requirements-linux-x86_64-py310.lock',
                         'pyscf_agent/resources/templates/llm.env', 'pyscf_agent/resources/templates/remote.ini',
                         'pyscf_agent/resources/templates/server-slurm.ini', 'pyproject.toml'):
            self.copy_script(relative)
        (self.root / 'distribution/offline/requirements-linux-x86_64-py310.lock').write_text('cafes-libdmet2==0.5\n')
        marker = self.root / 'unexpected-operation'
        fake = self.root / 'python-no-build'
        fake.write_text('#!/bin/sh\n'
                        'if [ "$1" = "-c" ]; then exit 0; fi\n'
                        'case "$1" in *check_optional_payloads.py) exec '
                        + shlex.quote(sys.executable) + ' "$@";; esac\n'
                        + 'touch ' + shlex.quote(str(marker)) + '\nexit 90\n')
        fake.chmod(0o755)
        result = subprocess.run(('bash', str(self.root / 'distribution/offline/package.sh'), '--python', str(fake)),
                                capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('optional runtime requirement', result.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse((self.root / 'dist').exists())

    def test_offline_installer_rejects_added_runtime_before_environment_mutation(self):
        shutil.copy2(ROOT / 'distribution/offline/install.sh', self.root / 'install_offline.sh')
        shutil.copy2(GUARD, self.root / 'check_optional_payloads.py')
        wheelhouse = self.root / 'wheelhouse'
        wheelhouse.mkdir()
        runtime = wheelhouse / 'renamed.whl'
        runtime.write_bytes(wheel_bytes('cafes-libdmet2'))
        project = wheelhouse / 'pyscf_agent-1-py3-none-any.whl'
        project.write_bytes(wheel_bytes('pyscf-agent'))
        checksums = self.root / 'WHEELHOUSE_SHA256SUMS.txt'

        def install(*listed):
            checksums.write_text(''.join(
                '{0}  ./{1}\n'.format(hashlib.sha256(item.read_bytes()).hexdigest(), item.name) for item in listed))
            return subprocess.run(
                ('bash', str(self.root / 'install_offline.sh'), '--python', sys.executable, '--prefix', str(prefix)),
                capture_output=True, text=True, timeout=30)

        (self.root / 'offline-requirements.lock').write_text('pyscf==2.13.0\n')
        (self.root / 'BUNDLE_TARGET.env').write_text('python_version=3.12\nmachine=x86_64\nminimum_glibc=2.17\n')
        prefix = self.root / 'untouched environment'
        result = install(runtime, project)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('runtime distribution', result.stderr)
        result = install(project)  # A wheel without a checksum.
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('do not match', result.stderr)
        self.assertFalse(prefix.exists())

    def test_lock_generator_rejects_resolved_optional_dependency_before_overwrite(self):
        self.copy_script('distribution/offline/generate-locks.sh')
        self.copy_script('distribution/check_optional_payloads.py')
        offline = self.root / 'distribution/offline'
        (offline / 'requirements-linux-x86_64.in').write_text('pyscf==2.13.0\n')
        output = offline / 'requirements-linux-x86_64-py310.lock'
        output.write_text('previous validated lock\n')
        fake = self.root / 'fake-uv'
        fake.write_text('#!/bin/sh\nwhile [ "$#" -gt 0 ]; do\n'
                        'if [ "$1" = "--output-file" ]; then shift; printf "libdmet2==0.5\\n" > "$1"; exit 0; fi\n'
                        'shift\ndone\nexit 90\n')
        fake.chmod(0o755)
        result = subprocess.run(('bash', str(offline / 'generate-locks.sh'), '--uv', str(fake), '--python-version', '3.10'),
                                env={**os.environ, 'PYTHON': sys.executable}, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('optional runtime requirement', result.stderr)
        self.assertEqual(output.read_text(), 'previous validated lock\n')


if __name__ == '__main__':
    unittest.main()
