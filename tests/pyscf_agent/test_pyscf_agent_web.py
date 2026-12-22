from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyscf_agent.web.server as web


class AgentWebServerTests(unittest.TestCase):
    def test_response_writer_ignores_only_a_client_disconnect(self):
        for error, ignored in ((BrokenPipeError(32, 'Broken pipe'), True), (OSError(5, 'I/O error'), False)):
            handler = object.__new__(web.AgentWebHandler)
            handler.send_response = lambda status: None
            handler.send_header = lambda key, value: None
            handler.end_headers = lambda: None
            handler.wfile = mock.Mock()
            handler.wfile.write.side_effect = error
            handler.close_connection = False
            with self.subTest(error=error), contextlib.nullcontext() if ignored else self.assertRaises(OSError):
                handler._write_response(web.HTTPStatus.OK, {'Content-Type': 'application/json'}, b'{}')
            self.assertEqual(handler.close_connection, ignored)

    def test_page_scripts_use_existing_elements_and_served_routes(self):
        from computational_study_agent.web_ui import build_study_index_html
        from pyscf_agent.web.ui import build_index_html
        from pyscf_agent.web.wiki_ui import render_wiki_page

        root = Path(__file__).resolve().parents[2]
        builder = root / 'model_hamiltonian_ui'
        server = Path(web.__file__).read_text(encoding='utf-8')
        for name, html in (
            ('assistant', build_index_html()), ('planner', build_study_index_html()),
            ('wiki', render_wiki_page()), ('builder', (builder / 'index.html').read_text(encoding='utf-8')),
        ):
            sources = re.findall(r'<script>(.*?)</script>', html, re.S)
            for source in re.findall(r'<script src="([^"?]+)', html):
                package = ('computational_study_agent' if 'computational-study/' in source else 'pyscf_agent')
                folder = builder if name == 'builder' else root / package / 'web_assets'
                sources.append((folder / source.rsplit('/', 1)[-1]).read_text(encoding='utf-8'))
            script = '\n'.join(sources)
            # Elements that a script dereferences at once; optional ones are tested for first.
            used = set(re.findall(r"getElementById\('([\w-]+)'\)\.", script))
            declared = set(re.findall(r'\bid="([\w-]+)"', html + script))
            declared.update(re.findall(r"\.id = '([\w-]+)'", script))
            with self.subTest(page=name):
                self.assertTrue(script)
                self.assertEqual(used - declared, set())
                self.assertEqual({route for route in re.findall(r'/api/[a-z][\w-]*', script)
                                  if route not in server}, set())

    def test_builder_static_assets_are_loaded_from_package_resources(self):
        index_asset = web._read_model_hamiltonian_builder_asset('index.html')
        self.assertIsNotNone(index_asset)
        asset_path, body = index_asset
        self.assertEqual(asset_path, 'index.html')
        self.assertIn(b'id="return-agent-ui"', body)

        example_asset = web._read_model_hamiltonian_builder_asset('examples/hubbard_chain.json')
        self.assertIsNotNone(example_asset)
        self.assertEqual(example_asset[0], 'examples/hubbard_chain.json')
        self.assertIn(b'"model"', example_asset[1])

        self.assertIsNone(web._read_model_hamiltonian_builder_asset('../setup.py'))
        self.assertIsNone(web._read_model_hamiltonian_builder_asset('/index.html'))

    def test_agent_and_planner_assets_are_loaded_from_package_resources(self):
        assistant_asset = web._read_agent_web_asset('assistant-core.js')
        self.assertIsNotNone(assistant_asset)
        self.assertEqual(assistant_asset[0], 'assistant-core.js')
        self.assertIn(b'function escapeHtml', assistant_asset[1])

        execution_target_asset = web._read_agent_web_asset('execution-targets.js')
        self.assertIsNotNone(execution_target_asset)
        self.assertIn(b'initializeExecutionTargetSelect', execution_target_asset[1])

        planner_asset = web._read_study_web_asset('planner-core.js')
        self.assertIsNotNone(planner_asset)
        self.assertEqual(planner_asset[0], 'planner-core.js')
        self.assertIn(b'function escapeHtml', planner_asset[1])

        self.assertIsNone(web._read_agent_web_asset('../setup.py'))
        self.assertIsNone(web._read_study_web_asset('/planner-core.js'))

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_builder_cell_grid_segments_subdivide_orthogonal_and_skew_cells(self):
        builder_dir = Path(__file__).resolve().parents[2] / 'model_hamiltonian_ui'
        script = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const builderDir = process.argv[1];
const context = { console, Math };
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(builderDir, 'rendering.js'), 'utf8'), context);

process.stdout.write(JSON.stringify({
  orthogonal: context.cellGridSegments(
    { x: 0, y: 0 },
    { x: 2, y: 0 },
    { x: 0, y: 2 },
    { x: 2, y: 2 },
  ),
  skew: context.cellGridSegments(
    { x: 0, y: 0 },
    { x: 2, y: 0 },
    { x: 1, y: 2 },
    { x: 2, y: 2 },
  ),
  single: context.cellGridSegments(
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 0, y: 1 },
    { x: 1, y: 1 },
  ),
}));
"""

        result = subprocess.run(
            [shutil.which('node'), '-e', script, str(builder_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        segments = json.loads(result.stdout)

        self.assertEqual(
            segments['orthogonal'],
            [
                {'start': {'x': 1, 'y': 0}, 'end': {'x': 1, 'y': 2}},
                {'start': {'x': 0, 'y': 1}, 'end': {'x': 2, 'y': 1}},
            ],
        )
        self.assertEqual(
            segments['skew'],
            [
                {'start': {'x': 1, 'y': 0}, 'end': {'x': 2, 'y': 2}},
                {'start': {'x': 0.5, 'y': 1}, 'end': {'x': 2.5, 'y': 1}},
            ],
        )
        self.assertEqual(segments['single'], [])

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_builder_finite_templates_preserve_primitive_cell_membership(self):
        builder_dir = Path(__file__).resolve().parents[2] / 'model_hamiltonian_ui'
        script = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const builderDir = process.argv[1];
const context = {
  console,
  Math,
  state: {
    representation: 'finite_cluster',
    globals: { epsilon: 0, U: 4, V: 0, t: -1, delta: 0.2 },
    dimension: 2,
    boundary: 'periodic',
    bondModulation: 'none',
  },
};
vm.createContext(context);
for (const file of ['hamiltonian.js', 'lattice_templates.js']) {
  vm.runInContext(fs.readFileSync(path.join(builderDir, file), 'utf8'), context);
}

function summarize(lattice) {
  const cells = new Set(lattice.sites.map((site) => site.cellIndex.join(',')));
  return {
    siteCount: lattice.sites.length,
    cellCount: cells.size,
    basisSize: lattice.primitiveCell.basis_size,
    basisIndices: Array.from(new Set(lattice.sites.map((site) => site.basisIndex))).sort(),
    sublattices: Array.from(new Set(lattice.sites.map((site) => site.sublattice))).sort(),
  };
}

process.stdout.write(JSON.stringify({
  triangular: summarize(context.createTriangular(2, 2)),
  honeycomb: summarize(context.createHoneycomb(2, 2)),
  kagome: summarize(context.createKagome(2, 2)),
}));
"""
        result = subprocess.run(
            [shutil.which('node'), '-e', script, str(builder_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(result.stdout)

        self.assertEqual(payload['triangular']['basisSize'], 1)
        self.assertEqual(payload['honeycomb']['cellCount'], 4)
        self.assertEqual(payload['honeycomb']['basisIndices'], [0, 1])
        self.assertEqual(payload['kagome']['siteCount'], 12)
        self.assertEqual(payload['kagome']['basisIndices'], [0, 1, 2])
        self.assertEqual(payload['kagome']['sublattices'], ['a', 'b', 'c'])

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_builder_bloch_templates_use_primitive_cells_and_cell_offsets(self):
        builder_dir = Path(__file__).resolve().parents[2] / 'model_hamiltonian_ui'
        script = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const builderDir = process.argv[1];
const context = {
  console,
  Math,
  state: {
    representation: 'bloch',
    globals: { epsilon: 0, U: 4, V: 0, t: -1, delta: 0.2 },
    dimension: 1,
    boundary: 'periodic',
    bondModulation: 'none',
  },
};
vm.createContext(context);
for (const file of ['hamiltonian.js', 'lattice_templates.js']) {
  vm.runInContext(fs.readFileSync(path.join(builderDir, file), 'utf8'), context);
}

function summarize(preset, dimension, width = 2) {
  context.state.dimension = dimension;
  const lattice = context.createBlochPrimitive(preset, width);
  return {
    sites: lattice.sites.length,
    bonds: lattice.bonds.length,
    periodic: lattice.bonds.filter((bond) => bond.periodic).length,
    offsetDimensions: Array.from(new Set(lattice.bonds.map((bond) => bond.cellOffset.length))),
    hermitian: lattice.bonds.every((bond) => bond.addHermitianConjugate),
  };
}

const payload = {
  chain: summarize('chain', 1),
  quasi: summarize('quasi_1d', 1, 3),
  square: summarize('square', 2),
  lieb: summarize('lieb', 2),
  honeycomb: summarize('honeycomb', 2),
  triangular: summarize('triangular', 2),
  kagome: summarize('kagome', 2),
  dice: summarize('dice', 2),
  squareOctagon: summarize('square_octagon', 2),
};
context.state.dimension = 1;
context.state.bondModulation = 'ssh';
const ssh = context.createBlochPrimitive('chain', 2);
payload.ssh = {
  sites: ssh.sites.length,
  bonds: ssh.bonds.length,
  kinds: ssh.bonds.map((bond) => bond.kind).sort(),
};
process.stdout.write(JSON.stringify(payload));
"""

        result = subprocess.run(
            [shutil.which('node'), '-e', script, str(builder_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        templates = json.loads(result.stdout)

        self.assertEqual(templates['chain'], {'sites': 1, 'bonds': 1, 'periodic': 1, 'offsetDimensions': [1], 'hermitian': True})
        self.assertEqual(templates['quasi'], {'sites': 3, 'bonds': 5, 'periodic': 3, 'offsetDimensions': [1], 'hermitian': True})
        self.assertEqual(templates['square'], {'sites': 1, 'bonds': 2, 'periodic': 2, 'offsetDimensions': [2], 'hermitian': True})
        self.assertEqual(templates['lieb']['sites'], 3)
        self.assertEqual(templates['lieb']['bonds'], 4)
        self.assertEqual(templates['honeycomb']['sites'], 2)
        self.assertEqual(templates['honeycomb']['bonds'], 3)
        self.assertEqual(templates['triangular']['bonds'], 3)
        self.assertEqual(templates['kagome']['bonds'], 6)
        self.assertEqual(templates['dice']['bonds'], 6)
        self.assertEqual(templates['squareOctagon']['bonds'], 6)
        self.assertEqual(templates['ssh'], {'sites': 2, 'bonds': 2, 'kinds': ['strong', 'weak']})

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_builder_small_periodic_lattices_keep_wrap_bonds(self):
        builder_dir = Path(__file__).resolve().parents[2] / 'model_hamiltonian_ui'
        script = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const builderDir = process.argv[1];
const context = {
  console,
  Math,
  state: {
    globals: { epsilon: 0, U: 4, V: 0, t: -1, delta: 0.2 },
    dimension: 1,
    boundary: 'open',
    bondModulation: 'none',
  },
};
vm.createContext(context);
for (const file of ['hamiltonian.js', 'lattice_templates.js']) {
  vm.runInContext(fs.readFileSync(path.join(builderDir, file), 'utf8'), context);
}

function degreeHistogram(lattice) {
  const degree = new Map(lattice.sites.map((site) => [site.id, 0]));
  lattice.bonds.forEach((bond) => {
    degree.set(bond.source, (degree.get(bond.source) || 0) + 1);
    degree.set(bond.target, (degree.get(bond.target) || 0) + 1);
  });
  const histogram = {};
  Array.from(degree.values()).forEach((value) => {
    histogram[value] = (histogram[value] || 0) + 1;
  });
  return histogram;
}

function summarize(boundary, buildLattice) {
  context.state.boundary = boundary;
  const lattice = buildLattice(boundary);
  return {
    sites: lattice.sites.length,
    bonds: lattice.bonds.length,
    periodic: lattice.bonds.filter((bond) => bond.periodic).length,
    degreeHistogram: degreeHistogram(lattice),
  };
}

process.stdout.write(JSON.stringify({
  chainOpen: summarize('open', () => context.createChain(2, false, false)),
  chainPeriodic: summarize('periodic', () => context.createChain(2, true, false)),
  zigzagOpen: summarize('open', () => context.createChain(2, false, true)),
  zigzagPeriodic: summarize('periodic', () => context.createChain(2, true, true)),
  quasiOpen: summarize('open', () => context.createQuasi1D(2, 2)),
  quasiPeriodic: summarize('periodic', () => context.createQuasi1D(2, 2)),
  squareOpen: summarize('open', () => context.createSquare(2, 2)),
  squarePeriodic: summarize('periodic', () => context.createSquare(2, 2)),
  liebOpen: summarize('open', () => context.createLieb(2, 2)),
  liebPeriodic: summarize('periodic', () => context.createLieb(2, 2)),
  honeycombOpen: summarize('open', () => context.createHoneycomb(2, 2)),
  honeycombPeriodic: summarize('periodic', () => context.createHoneycomb(2, 2)),
  triangularOpen: summarize('open', () => context.createTriangular(2, 2)),
  triangularPeriodic: summarize('periodic', () => context.createTriangular(2, 2)),
  kagomeOpen: summarize('open', () => context.createKagome(2, 2)),
  kagomePeriodic: summarize('periodic', () => context.createKagome(2, 2)),
  diceOpen: summarize('open', () => context.createDice(2, 2)),
  dicePeriodic: summarize('periodic', () => context.createDice(2, 2)),
  squareOctagonOpen: summarize('open', () => context.createSquareOctagon(2, 2)),
  squareOctagonPeriodic: summarize('periodic', () => context.createSquareOctagon(2, 2)),
}));
"""

        result = subprocess.run(
            [shutil.which('node'), '-e', script, str(builder_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        counts = json.loads(result.stdout)

        expected = {
            'chainOpen': {'sites': 2, 'bonds': 1, 'periodic': 0, 'degreeHistogram': {'1': 2}},
            'chainPeriodic': {'sites': 2, 'bonds': 2, 'periodic': 1, 'degreeHistogram': {'2': 2}},
            'zigzagOpen': {'sites': 2, 'bonds': 1, 'periodic': 0, 'degreeHistogram': {'1': 2}},
            'zigzagPeriodic': {'sites': 2, 'bonds': 2, 'periodic': 1, 'degreeHistogram': {'2': 2}},
            'quasiOpen': {'sites': 4, 'bonds': 4, 'periodic': 0, 'degreeHistogram': {'2': 4}},
            'quasiPeriodic': {'sites': 4, 'bonds': 6, 'periodic': 2, 'degreeHistogram': {'3': 4}},
            'squareOpen': {'sites': 4, 'bonds': 4, 'periodic': 0, 'degreeHistogram': {'2': 4}},
            'squarePeriodic': {'sites': 4, 'bonds': 8, 'periodic': 4, 'degreeHistogram': {'4': 4}},
            'liebOpen': {'sites': 12, 'bonds': 12, 'periodic': 0, 'degreeHistogram': {'1': 4, '2': 5, '3': 2, '4': 1}},
            'liebPeriodic': {'sites': 12, 'bonds': 16, 'periodic': 4, 'degreeHistogram': {'2': 8, '4': 4}},
            'honeycombOpen': {'sites': 8, 'bonds': 7, 'periodic': 0, 'degreeHistogram': {'1': 4, '2': 2, '3': 2}},
            'honeycombPeriodic': {'sites': 8, 'bonds': 12, 'periodic': 5, 'degreeHistogram': {'3': 8}},
            'triangularOpen': {'sites': 4, 'bonds': 5, 'periodic': 0, 'degreeHistogram': {'2': 2, '3': 2}},
            'triangularPeriodic': {'sites': 4, 'bonds': 12, 'periodic': 7, 'degreeHistogram': {'6': 4}},
            'kagomeOpen': {'sites': 12, 'bonds': 17, 'periodic': 0, 'degreeHistogram': {'2': 5, '3': 4, '4': 3}},
            'kagomePeriodic': {'sites': 12, 'bonds': 24, 'periodic': 7, 'degreeHistogram': {'4': 12}},
            'diceOpen': {'sites': 16, 'bonds': 17, 'periodic': 0, 'degreeHistogram': {'1': 7, '2': 5, '3': 1, '4': 2, '6': 1}},
            'dicePeriodic': {'sites': 16, 'bonds': 24, 'periodic': 7, 'degreeHistogram': {'2': 12, '6': 4}},
            'squareOctagonOpen': {'sites': 16, 'bonds': 20, 'periodic': 0, 'degreeHistogram': {'2': 8, '3': 8}},
            'squareOctagonPeriodic': {'sites': 16, 'bonds': 24, 'periodic': 4, 'degreeHistogram': {'3': 16}},
        }
        self.assertEqual(counts, expected)

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_builder_single_cell_2d_lattices_preserve_periodic_coordination(self):
        builder_dir = Path(__file__).resolve().parents[2] / 'model_hamiltonian_ui'
        script = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const builderDir = process.argv[1];
const context = {
  console,
  Math,
  state: {
    globals: { epsilon: 0, U: 4, V: 0, t: -1, delta: 0.2 },
    dimension: 2,
    boundary: 'periodic',
    bondModulation: 'none',
  },
};
vm.createContext(context);
for (const file of ['hamiltonian.js', 'lattice_templates.js']) {
  vm.runInContext(fs.readFileSync(path.join(builderDir, file), 'utf8'), context);
}

function summarize(buildLattice, lx = 1, ly = 1) {
  const lattice = buildLattice(lx, ly);
  const degrees = new Map(lattice.sites.map((site) => [site.id, 0]));
  lattice.bonds.forEach((bond) => {
    degrees.set(bond.source, (degrees.get(bond.source) || 0) + 1);
    degrees.set(bond.target, (degrees.get(bond.target) || 0) + 1);
  });
  return {
    sites: lattice.sites.length,
    bonds: lattice.bonds.length,
    periodic: lattice.bonds.filter((bond) => bond.periodic).length,
    degrees: Array.from(degrees.values()).sort((left, right) => left - right),
  };
}

process.stdout.write(JSON.stringify({
  square: summarize(context.createSquare),
  lieb: summarize(context.createLieb),
  honeycomb: summarize(context.createHoneycomb),
  triangular: summarize(context.createTriangular),
  kagome: summarize(context.createKagome),
  dice: summarize(context.createDice),
  squareOctagon: summarize(context.createSquareOctagon),
  squareOneByTwo: summarize(context.createSquare, 1, 2),
  squareTwoByOne: summarize(context.createSquare, 2, 1),
}));
"""

        result = subprocess.run(
            [shutil.which('node'), '-e', script, str(builder_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        summaries = json.loads(result.stdout)

        self.assertEqual(summaries['square'], {'sites': 1, 'bonds': 2, 'periodic': 2, 'degrees': [4]})
        self.assertEqual(summaries['lieb'], {'sites': 3, 'bonds': 4, 'periodic': 2, 'degrees': [2, 2, 4]})
        self.assertEqual(summaries['honeycomb'], {'sites': 2, 'bonds': 3, 'periodic': 2, 'degrees': [3, 3]})
        self.assertEqual(summaries['triangular'], {'sites': 1, 'bonds': 3, 'periodic': 3, 'degrees': [6]})
        self.assertEqual(summaries['kagome'], {'sites': 3, 'bonds': 6, 'periodic': 3, 'degrees': [4, 4, 4]})
        self.assertEqual(summaries['dice'], {'sites': 4, 'bonds': 6, 'periodic': 3, 'degrees': [2, 2, 2, 6]})
        self.assertEqual(summaries['squareOctagon'], {'sites': 4, 'bonds': 6, 'periodic': 2, 'degrees': [3, 3, 3, 3]})
        self.assertEqual(summaries['squareOneByTwo'], {'sites': 2, 'bonds': 4, 'periodic': 3, 'degrees': [4, 4]})
        self.assertEqual(summaries['squareTwoByOne'], {'sites': 2, 'bonds': 4, 'periodic': 3, 'degrees': [4, 4]})

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_builder_offset_bond_generation_preserves_ssh_alternation(self):
        builder_dir = Path(__file__).resolve().parents[2] / 'model_hamiltonian_ui'
        script = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const builderDir = process.argv[1];
const context = {
  console,
  Math,
  state: {
    globals: { epsilon: 0, U: 4, V: 0, t: -1, delta: 0.2 },
    dimension: 1,
    boundary: 'open',
    bondModulation: 'ssh',
  },
};
vm.createContext(context);
for (const file of ['hamiltonian.js', 'lattice_templates.js']) {
  vm.runInContext(fs.readFileSync(path.join(builderDir, file), 'utf8'), context);
}

function kindsFor(lattice) {
  return lattice.bonds.map((bond) => ({
    source: bond.source,
    target: bond.target,
    kind: bond.kind,
    periodic: Boolean(bond.periodic),
  }));
}

const chainOpen = kindsFor(context.createChain(6, false, false));
const chainPeriodic = kindsFor(context.createChain(6, true, false));
context.state.boundary = 'periodic';
const quasiPeriodic = kindsFor(context.createQuasi1D(4, 2));
process.stdout.write(JSON.stringify({ chainOpen, chainPeriodic, quasiPeriodic }));
"""

        result = subprocess.run(
            [shutil.which('node'), '-e', script, str(builder_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        kinds = json.loads(result.stdout)

        self.assertEqual(
            [bond['kind'] for bond in kinds['chainOpen']],
            ['strong', 'weak', 'strong', 'weak', 'strong'],
        )
        self.assertEqual(
            [bond['kind'] for bond in kinds['chainPeriodic']],
            ['strong', 'weak', 'strong', 'weak', 'strong', 'weak'],
        )
        self.assertEqual(
            [bond for bond in kinds['chainPeriodic'] if bond['periodic']],
            [{'source': 0, 'target': 5, 'kind': 'weak', 'periodic': True}],
        )
        self.assertEqual(
            [bond['kind'] for bond in kinds['quasiPeriodic'] if bond['source'] % 2 == bond['target'] % 2],
            ['strong', 'strong', 'weak', 'weak', 'strong', 'strong', 'weak', 'weak'],
        )
        self.assertEqual(
            [bond for bond in kinds['quasiPeriodic'] if bond['periodic']],
            [
                {'source': 0, 'target': 6, 'kind': 'weak', 'periodic': True},
                {'source': 1, 'target': 7, 'kind': 'weak', 'periodic': True},
            ],
        )
        self.assertEqual(
            [bond['kind'] for bond in kinds['quasiPeriodic'] if bond['source'] % 2 != bond['target'] % 2],
            ['strong', 'strong', 'strong', 'strong'],
        )

    def test_save_model_hamiltonian_input_file_writes_expected_locations(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            content = 'model_spec = {"model": "hubbard"}\n'

            with self.subTest('explicit output path'):
                output_path = Path(tmpdir) / 'nested' / 'pyscf_model_hamiltonian_input.py'
                result = web.save_model_hamiltonian_input_file(content, output_path)

                self.assertEqual(result['status'], 'ok')
                self.assertEqual(result['path'], str(output_path))
                self.assertEqual(result['run_dir'], str(output_path.parent))
                self.assertEqual(output_path.read_text(encoding='utf-8'), content)

            with self.subTest('work dir and run id'):
                result = web.save_model_hamiltonian_input_file(
                    content,
                    work_dir=tmpdir,
                    run_id='builder-test',
                )

                logical_tmpdir = Path(os.path.abspath(tmpdir))
                expected_path = logical_tmpdir / 'builder-test' / 'input-builder-model-hamiltonian.py'
                self.assertEqual(result['status'], 'ok')
                self.assertEqual(result['run_id'], 'builder-test')
                self.assertEqual(result['work_dir'], str(logical_tmpdir))
                self.assertEqual(result['path'], str(expected_path))
                self.assertEqual(expected_path.read_text(encoding='utf-8'), content)

            with self.subTest('run directory path is not nested twice'):
                logical_tmpdir = Path(os.path.abspath(tmpdir))
                run_dir = logical_tmpdir / 'builder-run'
                result = web.save_model_hamiltonian_input_file(
                    content,
                    work_dir=str(run_dir),
                    run_id='builder-run',
                )

                expected_path = run_dir / 'input-builder-model-hamiltonian.py'
                self.assertEqual(result['work_dir'], str(logical_tmpdir))
                self.assertEqual(result['run_dir'], str(run_dir))
                self.assertEqual(result['path'], str(expected_path))
                self.assertFalse((run_dir / 'builder-run').exists())

    def test_save_model_hamiltonian_input_file_rejects_empty_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'pyscf_model_hamiltonian_input.py'

            with self.assertRaises(ValueError):
                web.save_model_hamiltonian_input_file('', output_path)

            self.assertFalse(output_path.exists())


if __name__ == '__main__':
    unittest.main()
