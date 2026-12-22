# CAFES Distribution

Run the build commands from the repository root. Artifacts go to `dist/` by
default. Install the build frontend for wheels, sdists, and offline bundles.

```sh
python -m pip install 'build>=1.2,<2'
```

| Product | Command | Purpose |
| --- | --- | --- |
| Python wheel and sdist | `python -m build` | Formal Python release, installable without a checkout |
| `cafes` wheel and sdist | `python -m build --outdir dist distribution/cafes` | Second PyPI name; no code, installs the same version of `pyscf-agent` |
| Source snapshot | `./distribution/package.sh` | Timestamped copy of the working tree for research transfer |
| Offline bundle | [Build an offline bundle](#offline-bundles) | Source snapshot, CAFES wheel, and pinned Linux x86_64 dependency wheels |

The PyPI project page shows `docs/pypi-description.md`, not `README.md`, because
PyPI cannot resolve the README's repository-relative links. Keep its links
absolute and pointing at the release tag.

Set the version of a release in every file that states it, then refresh the
saved workshop outputs with `workshop/execute_notebooks.py`:

```sh
python distribution/set_version.py 0.3.2
```

Each release has the same version under both PyPI names. Upload `pyscf-agent`
first, because `cafes` depends on it.

Source snapshots and offline bundles omit private configuration in any folder,
files that Git ignores, Git metadata, environments, caches, build outputs, local
QM9 upload packages, and manuscript material (`docs/si/`, `manuscript/`). Run
data are omitted by default.

## Offline bundles

Build on a machine with internet access. Set `--python-version` to match the
target host's CPython version.

```sh
./distribution/offline/package.sh --python-version 3.10
```

The bundle's `install_offline.sh` verifies all wheel hashes before installing.
See the [target-host installation steps](../docs/guides/installation.md#offline-linux-bundles).

### Regenerating locks

The input file is `offline/requirements-linux-x86_64.in`. Regenerate the locks
for CPython 3.10–3.14 with these commands.

```sh
python -m pip install 'uv>=0.8,<1'
./distribution/offline/generate-locks.sh
```

The minimum glibc version is 2.17 for Python 3.10–3.13 and 2.28 for Python 3.14.
Passing `--python-version 3.15` to the lock generator runs a readiness check.

## Optional runtimes are not distributed

libDMET, libDMET2 and user-built `cafes-libdmet2` wheels must not be included in
the CAFES wheel, sdist, source snapshot or offline bundle; only the CAFES
adapters, examples and documentation are. Users build the wheel themselves with
[`tools/package_libdmet2_namespace.py`](../tools/package_libdmet2_namespace.py),
as described in the [libDMET2 guide](../docs/guides/libdmet2.md).

The packaging scripts enforce this: they check the staged source, the
requirements, the downloaded or built wheels and the final wheelhouse, and stop
with an error (without deleting user files) if a runtime payload is found,
including renamed wheels. Check a formal release before publishing:

```sh
python distribution/check_optional_payloads.py dist/pyscf_agent-*.whl dist/pyscf_agent-*.tar.gz
python distribution/check_sdist.py dist/pyscf_agent-*.tar.gz   # every file is tracked by Git
```

The check accepts wheels, source archives, staged source trees and wheelhouse
directories, and builds or installs nothing.

See the [verification guide](../docs/guides/verification-and-distribution.md)
for tests and scientific benchmarks.
