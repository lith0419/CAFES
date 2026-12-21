#!/usr/bin/env python3
"""Select a curated pilot from the original QM9 archive; run no calculations.

Requires numpy, RDKit and PySCF. Source directory must contain the three
official Figshare files and article metadata named in SOURCE_FILES below.
Usage: python -m tools.datasets.qm9.pilot --source-dir ../../tmp/qm9-source
"""
from __future__ import annotations

from tools.datasets.qm9.common import digest, numeric as number, canonical, OFFICIAL_SOURCE_FILES as SOURCE_FILES, DIFFICULT_QM9_IDS as DIFFICULT_IDS

import argparse
import csv
import hashlib
import json
import re
import shutil
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem import Draw, rdDetermineBonds, rdMolDescriptors
from pyscf import gto
import pyscf


# Named chemical motifs for an interpretable pilot, not a random QM9 sample.
# English names are display labels; SMILES and original QM9 IDs define identity.
TARGETS = [
    ('methane', 'C', 'small', 'Alkane for a minimal run'),
    ('water', 'O', 'small', 'Small oxygen compound for a minimal run'),
    ('methanol', 'CO', 'small', 'Alcohol'),
    ('ammonia', 'N', 'small', 'Small nitrogen compound for a minimal run'),
    ('acetylene', 'C#C', 'small', 'Carbon–carbon triple bond'),
    ('ethanol', 'CCO', 'small', 'Alcohol with conformational flexibility'),
    ('acetonitrile', 'CC#N', 'small', 'Nitrile with a triple bond'),
    ('acetaldehyde', 'CC=O', 'small', 'Aldehyde with a carbonyl group'),
    ('acetone', 'CC(=O)C', 'medium', 'Ketone'),
    ('urea', 'NC(N)=O', 'medium', 'Carbonyl with two nitrogens for amide comparison'),
    ('acetamide', 'CC(N)=O', 'medium', 'Amide'),
    ('isobutane', 'CC(C)C', 'medium', 'Branched alkane'),
    ('1-propanol', 'CCCO', 'medium', 'Alcohol with a flexible chain'),
    ('methyl acetate', 'COC(C)=O', 'medium', 'Ester'),
    ('diethyl ether', 'CCOCC', 'medium', 'Ether with a flexible chain'),
    ('butanenitrile', 'CCCC#N', 'medium', 'Nitrile for chain-length comparison'),
    ('tetrahydrofuran', 'C1CCOC1', 'medium', 'Saturated five-membered oxygen ring'),
    ('pyrrole', 'c1cc[nH]c1', 'medium', 'Aromatic five-membered nitrogen ring'),
    ('furan', 'c1ccoc1', 'medium', 'Aromatic five-membered oxygen ring'),
    ('tetrafluoromethane', 'FC(F)(F)F', 'medium', 'Multiple fluorines and no hydrogen atoms'),
    ('n-hexane', 'CCCCCC', 'large', 'Flexible long-chain alkane'),
    ('cyclohexane', 'C1CCCCC1', 'large', 'Saturated six-membered carbon ring'),
    ('benzene', 'c1ccccc1', 'large', 'Aromatic carbon ring'),
    ('pyridine', 'c1ccncc1', 'large', 'Aromatic six-membered nitrogen ring'),
    ('pyrimidine', 'c1cncnc1', 'large', 'Aromatic heterocycle with two nitrogens'),
    ('2-pyrrolidone', 'O=C1CCCN1', 'large', 'Five-membered lactam'),
    ('1,4-dioxane', 'C1COCCO1', 'large', 'Saturated six-membered ring with two oxygens'),
    ('phenol', 'Oc1ccccc1', 'large', 'Aromatic hydroxyl group'),
    ('aniline', 'Nc1ccccc1', 'large', 'Aromatic amine'),
    ('fluorobenzene', 'Fc1ccccc1', 'large', 'Aromatic C–F bond'),
    ('cyclohexanone', 'O=C1CCCCC1', 'large', 'Cyclic ketone'),
    ('ethyl acetate', 'CCOC(C)=O', 'large', 'Ester for chain-length comparison'),
    ('ethylbenzene', 'CCc1ccccc1', 'stress', 'Aromatic ring with a flexible side chain'),
    ('anisole', 'COc1ccccc1', 'stress', 'Aromatic ether'),
    ('acetophenone', 'CC(=O)c1ccccc1', 'stress', 'Aromatic ketone with 9 heavy atoms'),
    ('benzamide', 'NC(=O)c1ccccc1', 'stress', 'Aromatic amide with 9 heavy atoms'),
    ('ethyl butyrate', 'CCCC(=O)OCC', 'stress', 'Flexible aliphatic ester'),
    ('1,4-difluorobenzene', 'Fc1ccc(F)cc1', 'stress', 'Multiple fluorines on an aromatic ring'),
    ('2-methoxyethyl acetate', 'COCCOC(C)=O', 'stress', 'Ether and ester with several rotatable bonds'),
    ('N-ethyl-2-pyrrolidone', 'CCN1CCCC1=O', 'stress', 'Lactam with a flexible side chain'),
]

GROUP_LABELS = {'small': 'Small molecules', 'medium': '4–5 heavy atoms', 'large': '6–7 heavy atoms', 'stress': '8–9 heavy atoms'}








def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[3] / 'datasets' / 'qm9_ccsdt_pilot_40')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    source_info = []
    for filename, (aid, fid, md5) in SOURCE_FILES.items():
        path = args.source_dir / filename
        if digest(path, 'md5') != md5:
            raise ValueError('Official MD5 mismatch: ' + filename)
        source_info.append({'filename': filename, 'article_id': aid, 'file_id': fid,
                            'url': 'https://ndownloader.figshare.com/files/' + fid,
                            'md5': md5, 'sha256': digest(path)})

    excluded = {int(m.group(1)) for line in (args.source_dir / 'uncharacterized.txt').read_text().splitlines()
                if (m := re.match(r'^\s*(\d+)\s', line))}
    assert len(excluded) == 3054, len(excluded)
    targets = {canonical(Chem.MolFromSmiles(row[1])): row for row in TARGETS}
    assert len(targets) == len(TARGETS) == 40
    element_counts = {tuple(sorted(Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(row[1])).GetAtoms()).items()))
                      for row in TARGETS}
    found = {}
    scanned = 0
    with tarfile.open(args.source_dir / 'dsgdb9nsd.xyz.tar.bz2', 'r|bz2') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.xyz'):
                continue
            raw = archive.extractfile(member).read()
            lines = raw.decode().splitlines()
            natoms = int(lines[0])
            qid = int(lines[1].split()[1])
            scanned += 1
            if qid in excluded or qid in DIFFICULT_IDS:
                continue
            counts = tuple(sorted(Counter(line.split()[0] for line in lines[2:2+natoms]).items()))
            if counts not in element_counts:
                continue
            smiles = lines[natoms+3].split()
            mol = Chem.MolFromSmiles(smiles[0])
            if mol is None:
                continue
            key = canonical(mol)
            if key not in targets:
                continue
            optimized = Chem.MolFromSmiles(smiles[1])
            if optimized is None or canonical(optimized) != key:
                raise ValueError(f'Geometry SMILES mismatch for selected molecule {qid}')
            if key in found:
                # Lowest original ID is the deterministic tie-break, not energy.
                if qid > found[key]['qm9_id']:
                    continue
            found[key] = {'qm9_id': qid, 'member': member.name, 'raw': raw, 'lines': lines,
                          'mol': mol, 'smiles_gdb9': smiles[0], 'smiles_optimized': smiles[1]}

    missing = [row[0] for key, row in targets.items() if key not in found]
    print(json.dumps({'scanned': scanned, 'found': len(found), 'missing': missing}, ensure_ascii=False), flush=True)
    if missing:
        raise RuntimeError('Selected molecules absent from eligible QM9 records: ' + ', '.join(missing))
    assert scanned == 133885

    for directory in ['xyz', 'source_originals', 'provenance']:
        (out / directory).mkdir(exist_ok=True)
    for filename in ['uncharacterized.txt', 'readme.txt']:
        shutil.copy2(args.source_dir / filename, out / 'provenance' / filename)
    for aid in ['1057646', '1057644', '1057641']:
        shutil.copy2(args.source_dir / f'article-{aid}.json', out / 'provenance' / f'article-{aid}.json')

    records, seeds, all_xyz, draw_mols, legends = [], [], [], [], []
    for order, target in enumerate(TARGETS, 1):
        name, input_smiles, group, reason = target
        key = canonical(Chem.MolFromSmiles(input_smiles))
        item = found[key]
        qid, lines, mol = item['qm9_id'], item['lines'], item['mol']
        natoms = int(lines[0])
        symbols = [line.split()[0] for line in lines[2:2+natoms]]
        positions = [[number(x) for x in line.split()[1:4]] for line in lines[2:2+natoms]]
        xyz_body = '\n'.join(' '.join(line.split()[:4]).replace('*^', 'e') for line in lines[2:2+natoms])
        qname = f'qm9_{qid:06d}'
        xyz = f'{natoms}\n{qname} | {name} | charge=0 spin=0 | Angstrom | original QM9 B3LYP/6-31G(2df,p) geometry\n{xyz_body}\n'
        atomic_numbers = [Chem.GetPeriodicTable().GetAtomicNumber(s) for s in symbols]
        nelectrons = sum(atomic_numbers)
        assert nelectrons % 2 == 0
        assert Chem.GetFormalCharge(mol) == 0
        assert sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) == 0
        assert len(Chem.GetMolFrags(mol)) == 1
        assert Counter(a.GetSymbol() for a in Chem.AddHs(mol).GetAtoms()) == Counter(symbols)
        coords = np.asarray(positions)
        assert np.isfinite(coords).all()
        distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)
        minimum_distance = float(distances[np.triu_indices(natoms, 1)].min())
        assert minimum_distance > 0.5
        xyz_mol = Chem.MolFromXYZBlock(xyz)
        rdDetermineBonds.DetermineBonds(xyz_mol, charge=0, allowChargedFragments=True)
        assert canonical(xyz_mol) == key, (qid, canonical(xyz_mol), key)
        frequencies = [number(value) for value in lines[natoms+2].split()]
        assert frequencies and min(frequencies) > 0, (qid, min(frequencies))
        # Basis construction only: no SCF, integrals, optimization or CC execution.
        pmol = gto.M(atom=list(zip(symbols, positions)), unit='Angstrom', charge=0,
                     spin=0, basis='def2-svp', verbose=0)
        nheavy = sum(z > 1 for z in atomic_numbers)
        nao = pmol.nao_nr()
        assert pmol.nelectron == nelectrons
        nocc = nelectrons // 2
        nvir = nao - nocc
        source_hash = hashlib.sha256(item['raw']).hexdigest()
        xyz_path = out / 'xyz' / (qname + '.xyz')
        xyz_path.write_text(xyz)
        (out / 'source_originals' / Path(item['member']).name).write_bytes(item['raw'])
        row = dict(selection_order=order, molecule_id=qname, qm9_id=qid,
                   name=name, group=group, selection_reason=reason,
                   formula=rdMolDescriptors.CalcMolFormula(mol), smiles=key,
                   smiles_gdb9=item['smiles_gdb9'], smiles_optimized=item['smiles_optimized'],
                   n_atoms=natoms, n_heavy_atoms=nheavy, n_electrons=nelectrons,
                   n_ao_def2_svp=nao, n_occ_rhf=nocc, n_vir_rhf=nvir,
                   suggested_frozen_core_orbitals=nheavy,
                   n_occ_if_frozen_1s=nocc-nheavy,
                   ring_count=rdMolDescriptors.CalcNumRings(mol),
                   rotatable_bonds=rdMolDescriptors.CalcNumRotatableBonds(mol),
                   min_distance_angstrom=minimum_distance,
                   min_source_frequency_cm1=min(frequencies), charge=0, spin=0,
                   coordinate_unit='Angstrom', xyz_path='xyz/' + xyz_path.name,
                   source_member=item['member'], source_sha256=source_hash,
                   excluded_by_qm9=False, geometry_connectivity_verified=True,
                   ccsdt_suitability='not_assessed')
        records.append(row)
        seeds.append(dict(molecule_id=qname, geometry_id='qm9_optimized_seed',
                          atomic_numbers=atomic_numbers, positions=positions,
                          coordinate_unit='Angstrom', charge=0, spin=0,
                          source={'dataset': 'QM9', 'qm9_id': qid,
                                  'geometry_level': 'B3LYP/6-31G(2df,p)',
                                  'archive_member': item['member'], 'sha256': source_hash,
                                  'doi': '10.6084/m9.figshare.978904_D12'}))
        all_xyz.append(xyz)
        draw_mols.append(mol)
        legends.append(f'{order:02d}  {name}\nQM9 {qid} | {nheavy} heavy | {nao} AO')

    (out / 'seeds.xyz').write_text(''.join(all_xyz))
    (out / 'seed_geometries.json').write_text(json.dumps({'seed_geometries': seeds}, indent=2) + '\n')
    (out / 'selection.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    with (out / 'selection.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    svg = Draw.MolsToGridImage(draw_mols, molsPerRow=5, subImgSize=(360, 260), legends=legends,
                              useSVG=True, legendFontSize=20, legendFraction=0.22)
    (out / 'molecules.svg').write_text(svg)
    img = Draw.MolsToGridImage(draw_mols, molsPerRow=5, subImgSize=(360, 260), legends=legends,
                              legendFontSize=20, legendFraction=0.22)
    img.save(out / 'molecules.png')
    manifest = {'schema': 'qm9-curated-pilot-v1', 'selection_count': len(records),
                'selection_method': 'Curated named chemical motifs; exact canonical SMILES matching; lowest QM9 ID tie-break.',
                'selection_is_statistically_representative': False,
                'source_archive_records_scanned': scanned, 'official_exclusion_count': len(excluded),
                'additional_difficult_geometry_ids_excluded': sorted(DIFFICULT_IDS),
                'source_files': source_info,
                'source_geometry_level': 'B3LYP/6-31G(2df,p)',
                'coordinates_modified': False, 'coordinate_unit': 'Angstrom',
                'source_license': 'CC0 (Figshare article metadata)',
                'rdkit_version': rdkit.__version__, 'pyscf_version': pyscf.__version__,
                'heavy_atom_counts': dict(sorted(Counter(r['n_heavy_atoms'] for r in records).items())),
                'groups': dict(Counter(r['group'] for r in records)),
                'ao_def2_svp_range': [min(r['n_ao_def2_svp'] for r in records), max(r['n_ao_def2_svp'] for r in records)],
                'validation': {'source_md5': 'passed', 'original_vs_optimized_smiles': 'passed',
                               'xyz_connectivity_vs_smiles': 'passed', 'unique_smiles_and_ids': 'passed',
                               'finite_coordinates': 'passed', 'positive_source_frequencies': 'passed',
                               'closed_shell_electron_count_and_no_graph_radicals': 'passed',
                               'pyscf_def2_svp_molecule_build': 'passed'},
                'new_quantum_calculations_executed': 0,
                'ccsdt_suitability': 'Not established; requires reference stability and correlation diagnostics.',
                'sampled_non_equilibrium_structures': 0}
    assert len({r['qm9_id'] for r in records}) == len(records)
    assert len({r['smiles'] for r in records}) == len(records)
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    table = ['|No.|QM9 ID|Molecule|Formula|Heavy atoms|def2-SVP AOs|Reason for selection|',
             '|---:|---:|---|---|---:|---:|---|']
    for r in records:
        table.append(f"|{r['selection_order']}|{r['qm9_id']}|[{r['name']}]({r['xyz_path']})|{r['formula']}|{r['n_heavy_atoms']}|{r['n_ao_def2_svp']}|{r['selection_reason']}|")
    readme = '''# QM9 starting geometries for a 40-molecule CCSD(T) pilot

This package contains one **original optimized QM9 geometry** for each of 40 distinct molecules.
These structures provide traceable starting points for CCSD(T) cost estimates and later sampling.
The pilot covers common chemical motifs by design. It includes 8 small molecules, 12 with
4–5 heavy atoms, 12 with 6–7 and 8 with 8–9. It does not represent the full QM9 distribution.

![Molecular structures](molecules.png)

## Files

- `xyz/` contains 40 XYZ files with the original atom order, orientation and coordinates in Å.
- `seeds.xyz` contains 40 frames in selection order, one per molecule.
- The `seed_geometries` array in `seed_geometries.json` supplies inputs in the agent's `MolecularGeometry` format.
- `selection.csv` and `selection.json` list names, SMILES, QM9 IDs, electron counts, atomic orbital (AO) counts and reasons for selection.
- `molecules.svg` and `molecules.png` show the 2D structures. AO counts use spherical def2-SVP basis functions.
- `source_originals/` preserves the original extended QM9 XYZ files with frequencies, properties, SMILES and InChI.
- `provenance/` stores the official exclusion list, README and Figshare metadata. See `manifest.json` for source checksums and validation results.

## Validation

The script scanned 133,885 official records and verified the MD5 checksums of three source files.
It excluded the 3,054 records flagged for inconsistent geometries and 11 difficult optimizations listed in the README.
All 40 structures passed checks on original versus optimized SMILES, connectivity reconstructed from XYZ,
element and hydrogen counts, neutral radical-free graphs, even electron counts, finite coordinates,
minimum interatomic distances and positive source frequencies. Building def2-SVP molecule objects in
PySCF confirmed electron and basis function counts without running SCF or coupled-cluster calculations.

RHF stability, correlation strength and CCSD(T) accuracy still require electronic structure checks.
`suggested_frozen_core_orbitals` counts one 1s orbital for each C, N, O or F atom. No core orbitals have been frozen.

## Geometry and labels

The original geometries were optimized at **B3LYP/6-31G(2df,p)**. They have had no further optimization
with def2-SVP or CCSD(T). The field `n_ao_def2_svp` supports cost estimates for the pilot.
No perturbed or MD geometries, new energy labels or forces have been generated.
The 40 inputs alone cannot establish a numerical reproduction of QH9 or a labeled CCSD(T) dataset.

Run single-point tests across all four size groups before expanding to 3 distinct configurations per molecule,
for 120 points in total. Compare mean and P95 runtime, memory, convergence and correlation diagnostics before
budgeting larger sampling and labeling runs. Split learning datasets by molecule to keep related configurations together.

## Structures

''' + '\n'.join(table) + '''

## Sources and reproduction

[Figshare data for 133885 GDB-9 molecules](https://doi.org/10.6084/m9.figshare.978904_D12)
and Ramakrishnan et al., *Scientific Data* **1**, 140022 (2014),
[doi.org/10.1038/sdata.2014.22](https://doi.org/10.1038/sdata.2014.22).
The official record lists CC0. The package retains the metadata.

The script requires Python, NumPy, RDKit 2025.09.6 and PySCF. See the manifest for installed versions.
Place the three source files listed in `manifest.json` and the corresponding Figshare article JSON files
in the same source directory. Run
`python -m tools.datasets.qm9.pilot --source-dir /path/to/source --output-dir /path/to/output`
from the project root. The script selects and validates structures without submitting calculations.
'''
    (out / 'README.md').write_text(readme)
    print(json.dumps({k: manifest[k] for k in ['selection_count', 'groups', 'heavy_atom_counts', 'ao_def2_svp_range', 'validation']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
