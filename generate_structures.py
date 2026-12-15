"""Generate periodic M2+ exchange structures; dry run unless --execute is passed.

Run from the repository root. No deletion, no relaxation, no HPC submission.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

from src.structures.efw_generator import ExtraFrameworkStructureGenerator
from src.structures.supercell import al_image_distance, pair_vector, shortest_translation, validate_matrix
from ase.geometry import find_mic
import json


def validate_structure(result, atoms, metadata):
    """Check assembled geometry, not just the stored placement diagnostics."""
    gen = result.generator
    c = result.placement_config
    P, det = validate_matrix(metadata['supercell_matrix'])
    al = np.asarray(metadata['al_indices'], dtype=int)
    m = int(metadata['metal_index'])
    symbols = np.asarray(atoms.get_chemical_symbols())
    expected_cell = P @ gen.cell
    expected_n = len(gen.atoms) * det + 1
    vector = pair_vector(gen, metadata['primitive_pair'])
    shortest = shortest_translation(atoms.cell.array)
    image = al_image_distance(atoms.cell.array, vector, shortest)
    distances = atoms.get_distances(m, np.arange(len(atoms)), mic=True)
    min_o = float(distances[symbols == 'O'].min())
    min_t = float(distances[np.isin(symbols, ['Si', 'Al'])].min())
    intrapair = float(atoms.get_distance(*al, mic=True))
    eps = 1e-6
    checks = {
        'pbc': bool(np.all(atoms.pbc)),
        'finite': bool(np.isfinite(atoms.positions).all() and np.isfinite(atoms.cell.array).all()),
        'determinant': det == metadata['n_primitive_cells'],
        'cell': bool(np.allclose(atoms.cell.array, expected_cell, atol=eps, rtol=0)),
        'atom_count': len(atoms) == expected_n,
        'composition': (np.sum(symbols == 'Al') == 2 and np.sum(symbols == c.metal) == 1
                        and np.sum(symbols == 'O') == 2 * np.sum(np.isin(symbols, ['Si', 'Al']))
                        and set(symbols) <= {'Si', 'Al', 'O', c.metal}),
        'indices': len(set(al)) == 2 and np.all(symbols[al] == 'Al') and symbols[m] == c.metal,
        'image_distance': image >= result.min_image_distance - eps,
        'image_metadata': abs(image - metadata['min_al_image_distance_A']) <= eps,
        'intended_pair': float(find_mic(atoms.positions[al[1]] - atoms.positions[al[0]] - vector, atoms.cell, pbc=True)[1]) <= eps,
        'oxygen_sterics': min_o >= c.r_steric_o - eps,
        'tetrahedral_sterics': min_t >= c.r_steric_t - eps,
        'oxygen_mapping': abs(min_o - metadata['seed']['min_FeO']) <= eps,
        'tetrahedral_mapping': abs(min_t - metadata['seed']['min_FeT']) <= eps,
    }
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise ValueError(f"{metadata['framework']} pair {metadata['primitive_pair']}: {failed}")
    return dict(n_atoms=len(atoms), min_al_image_distance_A=image,
                shortest_translation_A=shortest, al_al_distance_A=float(np.linalg.norm(vector)),
                al_al_mic_A=intrapair,
                min_metal_O_A=min_o, min_metal_T_A=min_t, valid=True)


def flatten_metadata(sid, atoms, metadata, diagnostics, pair_record):
    row = {'structure_id': sid, **{k:v for k,v in metadata.items() if k not in ('seed','placement_config','pair_diagnostics')},
           **{k:v for k,v in metadata['seed'].items() if k!='position'},
           **{f'param_{k}':v for k,v in metadata['placement_config'].items()}, **diagnostics}
    row['chemical_formula'] = atoms.get_chemical_formula()
    for symbol in ('Si','Al','O',metadata['metal']): row[f'n_{symbol}']=atoms.symbols.count(symbol)
    row['Si_Al_ratio']=row['n_Si']/row['n_Al']
    for name,value in zip(('cell_a','cell_b','cell_c','cell_alpha','cell_beta','cell_gamma'),atoms.cell.cellpar()): row[name]=value
    row['volume_A3']=atoms.get_volume()
    for axis,x,y in zip('xyz',atoms.positions[metadata['metal_index']],metadata['seed']['position']):
        row[f'position_{axis}']=x; row[f'primitive_position_{axis}']=y
    for i in range(3):
        for j in range(3): row[f'P{i+1}{j+1}']=metadata['supercell_matrix'][i][j]
    for axis,value in zip('abc',metadata['repeat'] or [None]*3): row[f'repeat_{axis}']=value
    for k,v in pair_record.items():
        if k.startswith('n_') or k in ('reason','accepted','min_oo_distance_A','orbit_outside_cutoff'):
            row[f'pair_{k}']=v
    return {k:json.dumps(v) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/structure_generation.yaml')
    parser.add_argument('--frameworks', nargs='+', help='Subset; default: all configured codes')
    parser.add_argument('--database', default='zeolite_dft')
    parser.add_argument('--execute', action='store_true', help='Enable MongoDB upserts')
    parser.add_argument('--create-indexes', action='store_true', help='Use DB.create_indexes before upload')
    parser.add_argument('--metadata', default='data/structure_summaries/structures.csv')
    parser.add_argument('--summary', default='generation_summary.csv')
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    generator = ExtraFrameworkStructureGenerator(config)
    codes = list(dict.fromkeys(args.frameworks or config['frameworks']['codes']))
    print('Mode:', 'DATABASE WRITE' if args.execute else 'DRY RUN (no DB connection)')
    print('Frameworks:', ', '.join(codes))
    print('Placement:', asdict(generator.placement_config))
    print('Supercell:', generator.supercell_mode, generator.supercell_method, generator.min_image_distance, 'Å')
    context = nullcontext(None)
    if args.execute:
        from src.db import DB
        context = DB(database=args.database)
    summaries = []
    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    all_metadata = []
    with context as db:
        if db is not None and args.create_indexes:
            db.create_indexes()
        for code in codes:
            result = generator.generate_framework(code, progress=True)
            summary = result.summary()
            print(summary, flush=True)
            seen = set()
            pair_lookup = {tuple(r['pair']):r for r in result.pairs.to_dict('records')}
            for sid, atoms, metadata in tqdm(result.iter_structures(), total=summary['n_structures'], desc=f'{code}: assemble'):
                diagnostics = validate_structure(result, atoms, metadata)
                row = flatten_metadata(sid, atoms, metadata, diagnostics, pair_lookup[tuple(metadata['primitive_pair'])])
                if sid in seen:
                    raise RuntimeError(f'Duplicate structure ID: {sid}')
                seen.add(sid)
                if db is not None:
                    db.put_atoms(sid, atoms, role='initial', metadata=metadata)
                    if len(seen) == 1:
                        restored = db.get_atoms(sid, verify=True)
                        if (not np.array_equal(restored.numbers, atoms.numbers)
                                or not np.allclose(restored.positions, atoms.positions, atol=1e-8, rtol=0)
                                or not np.allclose(restored.cell.array, atoms.cell.array, atol=1e-8, rtol=0)
                                or not np.array_equal(restored.pbc, atoms.pbc)):
                            raise RuntimeError(f'DB round-trip mismatch: {sid}')
                all_metadata.append(row)
            if len(seen) != summary['n_structures']:
                raise RuntimeError(f'{code}: generated count mismatch')
            summaries.append(dict(summary, n_validated=len(seen), n_upserted=len(seen) if db is not None else 0))
            path = Path(args.summary)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(summaries).to_csv(path, index=False)
            tmp = metadata_path.with_suffix(metadata_path.suffix+'.tmp')
            pd.DataFrame(all_metadata).to_csv(tmp,index=False)
            tmp.replace(metadata_path)
            print(f'{code}: {len(seen)} validated; summary saved to {path}', flush=True)
    print(f"Total validated: {sum(r['n_validated'] for r in summaries):,}")
    print(f"Total upserted: {sum(r['n_upserted'] for r in summaries):,}")


if __name__ == '__main__':
    main()
