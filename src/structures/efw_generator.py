"""Load pristine frameworks and assemble periodic bare divalent exchange sites.

Placement and symmetry reduction are performed exclusively in the primitive
framework. No database writes or ring classification are performed here.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import spglib
from ase import Atoms
from ase.io import read
from ase.geometry import find_mic
from .hybrid_cation_generator import HybridCationGenerator, PlacementConfig
from .supercell import select_matrix, evaluate_matrix_choice, pair_vector


def _plain(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,dict): return {k:_plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [_plain(v) for v in value]
    return value


@dataclass
class FrameworkResult:
    framework: str
    generator: HybridCationGenerator
    pairs: pd.DataFrame
    supercells: dict
    placement_config: PlacementConfig
    min_image_distance: float
    framework_hash: str

    def iter_structures(self):
        """Yield (structure_id, ASE Atoms, metadata), without retaining all atoms."""
        gen=self.generator
        for row in self.pairs.itertuples(index=False):
            if not row.accepted: continue
            pair=tuple(row.pair)
            choice=self.supercells[pair]
            for seed in row.seeds:
                atoms=gen.make_structure(pair,seed['position'],matrix=choice.matrix,min_image_distance=self.min_image_distance)
                al=atoms.info['al_indices']; metal=atoms.info['metal_index']
                if len(set(al))!=2 or atoms.symbols.count('Al')!=2 or atoms.symbols.count(gen.config.metal)!=1:
                    raise RuntimeError('Incorrect defect stoichiometry')
                # Validate that wrapping did not change the intended pair or seed.
                expected=pair_vector(gen,pair)
                _,error=find_mic(atoms.positions[al[1]]-atoms.positions[al[0]]-expected,atoms.cell,pbc=True)
                if error>1e-6: raise RuntimeError('Al mapping mismatch')
                _,error=find_mic(atoms.positions[metal]-np.asarray(seed['position']),atoms.cell,pbc=True)
                if error>1e-6: raise RuntimeError('Metal mapping mismatch')
                metadata=_plain(dict(framework=self.framework,metal=gen.config.metal,site_type='m2plus',
                    primitive_pair=pair,pair_id=row.pair_id,multiplicity=row.multiplicity,
                    al_al_distance_A=row.al_distance_A,al_indices=al,metal_index=metal,
                    repeat=choice.repeat,supercell_matrix=choice.matrix,n_primitive_cells=choice.n_cells,shortest_translation_A=choice.shortest_translation_A,
                    min_al_image_distance_A=choice.min_al_image_distance_A,
                    required_al_image_distance_A=self.min_image_distance,
                    seed=seed,pair_diagnostics={k:v for k,v in row._asdict().items() if k.startswith('n_') or k in ('reason','accepted','min_oo_distance_A','orbit_outside_cutoff')},
                    placement_config=asdict(self.placement_config),framework_hash=self.framework_hash,
                    generator_version='hybrid-periodic-v2'))
                identity=json.dumps(metadata,sort_keys=True,separators=(',',':'),allow_nan=False)
                digest=hashlib.sha256(identity.encode()).hexdigest()[:20]
                sid=f'{self.framework}_{gen.config.metal}_{digest}'
                metadata['al_configuration_id']=f'{self.framework}_{self.framework_hash[:12]}_'+ '_'.join(map(str,pair))
                atoms.info.update(metadata,site_id=sid)
                yield sid,atoms,metadata

    def summary(self):
        accepted=self.pairs[self.pairs.accepted] if len(self.pairs) else self.pairs
        choices=list(self.supercells.values())
        return dict(framework=self.framework,n_primitive_atoms=len(self.generator.atoms),n_pairs=len(self.pairs),
                    n_accepted_pairs=len(accepted),n_structures=int(accepted.n_metal_seeds.sum()) if len(accepted) else 0,
                    supercell_matrices=sorted(set(c.matrix for c in choices)),
                    repeats=sorted(set(c.repeat for c in choices if c.repeat is not None)),
                    n_primitive_cells=sorted(set(c.n_cells for c in choices)),
                    min_al_image_distance_A=min((c.min_al_image_distance_A for c in choices),default=None),
                    max_structure_atoms=max((c.n_cells*len(self.generator.atoms)+1 for c in choices),default=0))


class ExtraFrameworkStructureGenerator:
    """Concrete generator (not a base class). One M2+ per two framework Al."""
    def __init__(self,config,placement_config=None,*,min_image_distance=None,supercell_mode=None,max_repeat=None,supercell_method=None):
        self.config=config
        fw=config['frameworks']
        sc=config.get('supercell',{})
        self.directory=Path(fw['directory'])
        self.primitive_symprec=float(fw.get('primitive_symprec',0.01))
        self.placement_config=placement_config or PlacementConfig(**config.get('hybrid_placement',{}))
        self.min_image_distance=float(sc.get('min_al_image_distance_A',10.) if min_image_distance is None else min_image_distance)
        self.supercell_mode=sc.get('mode','framework') if supercell_mode is None else supercell_mode
        self.supercell_method=sc.get('method','general') if supercell_method is None else supercell_method
        if self.supercell_method not in ('general','diagonal'): raise ValueError('method must be general or diagonal')
        self.max_repeat=sc.get('max_repeat',8) if max_repeat is None else max_repeat
        if self.supercell_mode not in ('framework','pair'): raise ValueError('mode must be framework or pair')
        self.framework=None; self.framework_code=None

    def load_framework(self,code):
        """Always load a primitive silica cell; legacy repeat settings ignored."""
        path=self.directory/f'{code}.cif'
        if code=='BEA' and not path.exists(): path=path.with_name('Beta_A.cif')
        if not path.exists(): raise FileNotFoundError(path)
        atoms=read(path,format='cif')
        atoms.pbc=True
        if set(atoms.numbers)!={8,14}: raise ValueError(f'{code}: expected pure silica')
        primitive=spglib.standardize_cell((atoms.cell.array,atoms.get_scaled_positions(),atoms.numbers),to_primitive=True,no_idealize=True,symprec=self.primitive_symprec)
        if primitive is None: raise ValueError(f'{code}: primitive conversion failed')
        cell,frac,numbers=primitive
        atoms=Atoms(numbers=numbers,scaled_positions=frac,cell=cell,pbc=True)
        if atoms.symbols.count('O')!=2*atoms.symbols.count('Si'): raise ValueError(f'{code}: expected SiO2 stoichiometry')
        atoms.wrap(eps=0)
        self.framework=atoms; self.framework_code=code
        return atoms.copy()

    def generate_framework(self,code,*,progress=False,pair_cutoff=None):
        gen=HybridCationGenerator(self.load_framework(code),self.placement_config)
        pairs=gen.enumerate_pairs(cutoff=pair_cutoff)
        results=gen.generate(pairs,progress=progress)
        accepted=[tuple(r.pair) for r in results.itertuples(index=False) if r.accepted]
        choices={}
        if accepted:
            if self.supercell_mode=='framework':
                common=select_matrix(gen,accepted,self.min_image_distance,self.max_repeat,self.supercell_method)
                choices={p:evaluate_matrix_choice(gen,[p],common.matrix) for p in accepted}
            else:
                choices={p:select_matrix(gen,[p],self.min_image_distance,self.max_repeat,self.supercell_method) for p in accepted}
        # Retain per-pair image diagnostics even with a common framework repeat.
        if len(results):
            results['supercell_matrix']=[choices[p].matrix if p in choices else None for p in results.pair]
            results['n_primitive_cells']=[choices[p].n_cells if p in choices else None for p in results.pair]
            results['repeat']=[choices[p].repeat if p in choices else None for p in results.pair]
            results['min_al_image_distance_A']=[choices[p].min_al_image_distance_A if p in choices else np.nan for p in results.pair]
        raw=json.dumps(_plain(dict(cell=gen.cell,positions=gen.pos,numbers=gen.atoms.numbers)),sort_keys=True,separators=(',',':'))
        fingerprint=hashlib.sha256(raw.encode()).hexdigest()
        return FrameworkResult(code,gen,results,choices,self.placement_config,self.min_image_distance,fingerprint)
