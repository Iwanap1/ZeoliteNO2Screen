"""Topology-independent geometric generation of bare divalent exchange sites.

Scores describe starting geometry, not energy. No BVSE or ZSE dependency.
Periodic pair keys are (i, j, sx, sy, sz) in the wrapped primitive cell.
"""
from dataclasses import dataclass
from itertools import combinations, product
from collections import defaultdict
import numpy as np
import pandas as pd
from ase import Atoms
from ase.neighborlist import neighbor_list
from ase.geometry import find_mic
from scipy.spatial import cKDTree, distance
from scipy.ndimage import maximum_filter, label
import spglib


@dataclass(frozen=True)
class PlacementConfig:
    metal: str = "Fe"

    # Framework connectivity
    r_bond_to: float = 2.1
    symprec: float = 0.01

    # Shared coordination and steric constraints
    r_coordination_o: float = 3.0
    r_steric_o: float = 1.4
    r_steric_t: float = 2.0

    # Grid and coordination scoring
    grid_spacing: float = 0.15
    r_target_o: float = 2.1
    sigma_coordination: float = 0.30

    # Candidate separation and symmetry
    delta_seed: float = 0.75
    tol_symmetry_seed: float = 0.30
    tol_cross_method: float = 0.30

    # Planar candidate generation
    include_planar: bool = True
    tol_planarity: float = 0.25
    tol_bond_spread: float = 0.50

    # Computational limits
    max_grid_points: int = 2_000_000


class HybridCationGenerator:
    def __init__(self, atoms, config=None):
        self.config = config or PlacementConfig()
        c = self.config
        if not (0 < c.r_steric_o < c.r_coordination_o and c.r_steric_t > 0 and c.grid_spacing > 0
                and c.r_target_o > 0 and c.sigma_coordination > 0 and c.r_bond_to > 0
                and c.symprec > 0 and c.tol_symmetry_seed > 0 and c.delta_seed > 0
                and c.tol_cross_method > 0 and c.tol_planarity >= 0 and c.tol_bond_spread >= 0
                and c.max_grid_points > 0):
            raise ValueError('Invalid placement parameters')
        if not np.all(atoms.pbc) or set(atoms.numbers) != {8,14}:
            raise ValueError('Supply a fully periodic pure-silica framework')
        self.atoms = atoms.copy()
        self.cell = self.atoms.cell.array.copy()
        self.inv = np.linalg.inv(self.cell)
        self.frac = self.atoms.get_scaled_positions(wrap=True)
        self.atoms.set_scaled_positions(self.frac)
        self.pos = self.atoms.positions.copy()
        self.T = np.flatnonzero(self.atoms.numbers == 14)
        self.connectivity = defaultdict(set)
        i,j,S = neighbor_list('ijS', self.atoms, c.r_bond_to)
        for a,b,s in zip(i,j,S):
            if self.atoms.numbers[a] == 14 and self.atoms.numbers[b] == 8:
                self.connectivity[int(a)].add((int(b), tuple(map(int,s))))
        if any(len(self.connectivity[t]) != 4 for t in self.T):
            raise ValueError('Expected exactly four O per tetrahedral site')
        self.operations = self._symmetry()

    @staticmethod
    def normalise(i,j,S):
        return min((int(i),int(j),*map(int,S)), (int(j),int(i),*map(int,-np.asarray(S))))

    def _symmetry(self):
        sym = spglib.get_symmetry((self.cell,self.frac,self.atoms.numbers),symprec=self.config.symprec)
        if sym is None: raise ValueError('Symmetry not found')
        ops = []
        for R,t in zip(sym['rotations'],sym['translations']):
            mapping, shifts = {}, {}
            for i in self.T:
                f = R@self.frac[i]+t
                _,d = find_mic((f-self.frac[self.T])@self.cell,self.cell,pbc=True)
                k = int(np.argmin(d)); j = int(self.T[k])
                if d[k] > max(0.05,2*self.config.symprec): raise ValueError('Symmetry mapping failed')
                mapping[int(i)] = j; shifts[int(i)] = np.rint(f-self.frac[j]).astype(int)
            if len(set(mapping.values())) != len(self.T): raise ValueError('Non-bijective symmetry')
            ops.append((R,t,mapping,shifts))
        return ops

    def oxygen_keys(self,pair):
        i,j,*S = pair
        return sorted(self.connectivity[i]), sorted((o,tuple(np.asarray(s)+S)) for o,s in self.connectivity[j])

    def enumerate_pairs(self, cutoff=None):
        c = self.config
        cutoff = 2*(c.r_bond_to+c.r_coordination_o) if cutoff is None else cutoff
        i,j,S,d = neighbor_list('ijSd',self.atoms,cutoff+1e-8)
        pairs = {}
        for a,b,s,r in zip(i,j,S,d):
            if self.atoms.numbers[a]!=14 or self.atoms.numbers[b]!=14 or r>cutoff+1e-8: continue
            if a==b and not np.any(s): continue
            key=self.normalise(a,b,s)
            o1,o2=self.oxygen_keys(key)
            if not set(o1)&set(o2): pairs[key]=float(r)
        remaining=set(pairs); records=[]
        while remaining:
            pair=min(remaining); a,b,*s=pair
            orbit={self.normalise(m[a],m[b],R@np.asarray(s)+sh[b]-sh[a]) for R,t,m,sh in self.operations}
            matches=orbit & pairs.keys()
            if not matches: raise RuntimeError('Empty orbit')
            records.append(dict(pair=pair,al_distance_A=pairs[pair],multiplicity=len(matches),orbit_outside_cutoff=len(orbit-pairs.keys())))
            remaining.difference_update(matches)
        df=pd.DataFrame(records,columns=['pair','al_distance_A','multiplicity','orbit_outside_cutoff']).sort_values('al_distance_A').reset_index(drop=True)
        df.insert(0,'pair_id',np.arange(len(df)))
        if df.multiplicity.sum()!=len(pairs): raise RuntimeError('Overlapping symmetry orbits')
        return df

    def _images(self,lower,upper,pair):
        # Cartesian box transformed to fractional bounds; works for skew cells.
        corners=np.array(list(product(*zip(lower,upper))))@self.inv
        lo=np.ceil(corners.min(0)-self.frac.max(0)-1e-9).astype(int)
        hi=np.floor(corners.max(0)-self.frac.min(0)+1e-9).astype(int)
        pos=[]; nums=[]; keys=[]
        a,b,*s=pair; al={(a,0,0,0),(b,*s)}
        for S in product(*(range(l,h+1) for l,h in zip(lo,hi))):
            p=self.pos+np.asarray(S)@self.cell
            keep=np.flatnonzero(np.all((p>=lower-1e-9)&(p<=upper+1e-9),axis=1))
            if not len(keep): continue
            k=[(int(i),*S) for i in keep]; z=self.atoms.numbers[keep].copy()
            z[[x in al for x in k]]=13
            pos.append(p[keep]); nums.append(z); keys.extend(k)
        return np.concatenate(pos),np.concatenate(nums),keys

    def _pair_symmetry(self,pair):
        i,j,*s=pair; s=np.asarray(s)
        for R,t,m,sh in self.operations:
            a,b=m[i],m[j]; A=sh[i]; B=R@s+sh[j]
            if a==i and b==j and np.array_equal(B-A,s): yield R,t-A
            elif a==j and b==i and np.array_equal(A-B,s): yield R,t-B

    def oxygen_positions(self, pair):
        keys1, keys2 = self.oxygen_keys(pair)
        if set(keys1) & set(keys2):
            raise ValueError('Al pair violates Lowenstein rule')
        return tuple(np.array([self.pos[o]+np.asarray(s)@self.cell for o,s in keys]) for keys in (keys1, keys2))

    def symmetry_images(self, pair, position):
        f = np.asarray(position) @ self.inv
        return np.array([position] + [(R@f+t)@self.cell for R,t in self._pair_symmetry(pair)])

    def thin(self, pair, positions, scores, separation):
        """Greedy score-ranked thinning, accounting for pair-preserving symmetry."""
        positions = np.asarray(positions).reshape(-1,3)
        selected = []
        for k in np.argsort(-np.asarray(scores), kind='stable'):
            if selected and distance.cdist(self.symmetry_images(pair, positions[k]), positions[selected]).min() < separation:
                continue
            selected.append(int(k))
        return np.asarray(selected, int)

    def coordination_weight(self, d):
        c = self.config
        return np.exp(-0.5*((d-c.r_target_o)/c.sigma_coordination)**2)

    def get_grid(self, pair):
        c = self.config
        O1,O2 = self.oxygen_positions(pair)
        lower = np.maximum(O1.min(0), O2.min(0))-c.r_coordination_o
        upper = np.minimum(O1.max(0), O2.max(0))+c.r_coordination_o
        if distance.cdist(O1,O2).min() > 2*c.r_coordination_o or np.any(lower>upper):
            return None
        shape = tuple(np.ceil((upper-lower)/c.grid_spacing).astype(int)+1)
        if np.prod(shape,dtype=np.int64)>c.max_grid_points:
            raise ValueError('Grid exceeds max_grid_points')
        grid = np.stack(np.meshgrid(*(np.linspace(l,u,n) for l,u,n in zip(lower,upper,shape)),indexing='ij'),axis=-1).reshape(-1,3)
        d1,d2 = distance.cdist(grid,O1),distance.cdist(grid,O2)
        shared = (d1.min(1)<=c.r_coordination_o)&(d2.min(1)<=c.r_coordination_o)
        margin = max(c.r_coordination_o,c.r_steric_t,c.r_steric_o)
        pos,z,_ = self._images(lower-margin,upper+margin,pair)
        ot,tt = cKDTree(pos[z==8]),cKDTree(pos[z!=8])
        mo,mt = ot.query(grid)[0],tt.query(grid)[0]
        feasible = shared&(mo>=c.r_steric_o)&(mt>=c.r_steric_t)
        C1,C2 = self.coordination_weight(d1).sum(1),self.coordination_weight(d2).sum(1)
        return dict(grid=grid,shape=shape,shared=shared,feasible=feasible,d1=d1,d2=d2,C1=C1,C2=C2,score=np.sqrt(C1*C2),min_mo=mo,min_mt=mt)

    def _grid_maxima(self, data):
        field=np.where(data['feasible'],data['score'],-np.inf).reshape(data['shape'])
        maxima=np.isfinite(field)&(field==maximum_filter(field,size=3,mode='constant',cval=-np.inf))
        groups,n=label(maxima,structure=np.ones((3,3,3),int))
        ids=[]
        for k in range(1,n+1):
            ix=np.flatnonzero(groups.ravel()==k)
            ids.append(ix[np.argmax(data['score'][ix])])
        return np.asarray(ids,int)

    def describe_position(self,pair,position):
        c=self.config; p=np.asarray(position); O1,O2=self.oxygen_positions(pair)
        d1,d2=np.linalg.norm(O1-p,axis=1),np.linalg.norm(O2-p,axis=1)
        C1,C2=self.coordination_weight(d1).sum(),self.coordination_weight(d2).sum()
        margin=max(5.,c.r_coordination_o,c.r_steric_t,c.r_steric_o)
        pos,z,_=self._images(p-margin,p+margin,pair)
        d=np.linalg.norm(pos-p,axis=1)
        mo=d[z==8].min(); mt=d[z!=8].min()
        i,j,*S=pair; r1=self.pos[i]; r2=self.pos[j]+np.asarray(S)@self.cell
        return dict(position=p.copy(),score=float(np.sqrt(C1*C2)),C1=float(C1),C2=float(C2),
                    min_FeO=float(mo),min_FeT=float(mt),min_FeO_Al1=float(d1.min()),min_FeO_Al2=float(d2.min()),
                    CN_Al1=int((d1<=c.r_coordination_o).sum()),CN_Al2=int((d2<=c.r_coordination_o).sum()),CN_total=int((d[z==8]<=c.r_coordination_o).sum()),
                    delta_Al_distance=float(np.linalg.norm(p-r1)-np.linalg.norm(p-r2)),
                    feasible=bool(mo>=c.r_steric_o and mt>=c.r_steric_t and d1.min()<=c.r_coordination_o and d2.min()<=c.r_coordination_o))

    def planar_candidates(self,pair):
        c=self.config; O1,O2=self.oxygen_positions(pair); records=[]
        for a,b in product(combinations(range(4),2),combinations(range(4),2)):
            O=np.vstack((O1[list(a)],O2[list(b)])); center=O.mean(0); x=O-center
            _,s,vh=np.linalg.svd(x,full_matrices=False)
            if s[1]<1e-6: continue
            rms=np.sqrt(np.mean((x@vh[-1])**2)); bonds=np.linalg.norm(x,axis=1)
            if rms>c.tol_planarity or bonds.min()<c.r_steric_o or bonds.max()>c.r_coordination_o or np.ptp(bonds)>c.tol_bond_spread: continue
            rec=self.describe_position(pair,center)
            if not rec['feasible']: continue
            rec.update(source='Planar',plane_rms=float(rms),bond_spread=float(np.ptp(bonds)),oxygen_indices_al1=a,oxygen_indices_al2=b,plane_normal=vh[-1].copy())
            records.append(rec)
        return records

    def place(self,pair,keep_grid=False):
        c=self.config; pair=tuple(map(int,pair)); O1,O2=self.oxygen_positions(pair)
        i,j,*S=pair; al_distance=np.linalg.norm(self.pos[j]+np.asarray(S)@self.cell-self.pos[i])
        oo=float(distance.cdist(O1,O2).min()); data=self.get_grid(pair)
        geometric=[]; planar=[]; raw=0
        if data is not None:
            ids=self._grid_maxima(data); raw=len(ids)
            keep=self.thin(pair,data['grid'][ids],data['score'][ids],max(c.tol_symmetry_seed,c.delta_seed))
            for k in ids[keep]:
                rec=self.describe_position(pair,data['grid'][k]); rec['source']='Geometric mean'; geometric.append(rec)
        # Planar candidates are evaluated independently, even if the discrete grid misses them.
        if c.include_planar and oo<=2*c.r_coordination_o:
            candidates=self.planar_candidates(pair)
            keep=self.thin(pair,[r['position'] for r in candidates],[r['score'] for r in candidates],max(c.tol_symmetry_seed,c.delta_seed))
            planar=[candidates[k] for k in keep]
        selected=planar.copy()
        for r in geometric:
            if planar and distance.cdist(self.symmetry_images(pair,r['position']),np.array([p['position'] for p in planar])).min()<c.tol_cross_method:
                continue
            selected.append(r)
        for k,r in enumerate(selected): r['seed_id']=k
        reason='Accepted' if selected else ('O environments too separated' if oo>2*c.r_coordination_o else 'No feasible candidate')
        result=dict(pair=pair,al_distance_A=float(al_distance),min_oo_distance_A=oo,accepted=bool(selected),reason=reason,
                    n_grid_points=0 if data is None else len(data['grid']),n_coordinating_points=0 if data is None else int(data['shared'].sum()),
                    n_feasible_points=0 if data is None else int(data['feasible'].sum()),n_raw_maxima=raw,
                    n_geometric_candidates=len(geometric),n_planar_candidates=len(planar),n_metal_seeds=len(selected),
                    n_geometric_seeds=sum(r['source']=='Geometric mean' for r in selected),n_planar_seeds=sum(r['source']=='Planar' for r in selected),
                    metal_positions=np.asarray([r['position'] for r in selected]).reshape(-1,3),seed_scores=np.asarray([r['score'] for r in selected]),seeds=selected)
        if keep_grid: result['grid_data']=data
        return result

    def generate(self,pairs=None,keep_grid=False,progress=False):
        if pairs is None: pairs=self.enumerate_pairs()
        rows=pairs.itertuples(index=False)
        if progress:
            from tqdm.auto import tqdm
            rows=tqdm(rows,total=len(pairs))
        records=[]
        for row in rows:
            rec=row._asdict(); rec.update(self.place(row.pair,keep_grid)); records.append(rec)
        return pd.DataFrame(records)

    def local_view(self,pair,metal_position=None,radius=10.):
        i,j,*s=pair; center=(self.pos[i]+self.pos[j]+np.asarray(s)@self.cell)/2
        p,z,_=self._images(center-radius,center+radius,pair)
        keep=np.linalg.norm(p-center,axis=1)<=radius
        view=Atoms(numbers=z[keep],positions=p[keep]-center,pbc=False)
        if metal_position is not None: view+=Atoms(self.config.metal,positions=[np.asarray(metal_position)-center])
        return view

    def make_structure(self,pair,metal_position,repeat=(1,1,1),min_image_distance=10.,*,matrix=None):
        """Repeat pristine silica, then substitute exactly two Al and append one metal."""
        from ase.build import make_supercell
        from .supercell import validate_matrix, evaluate_matrix_choice
        if matrix is None:
            repeat = np.asarray(repeat)
            if repeat.shape != (3,) or np.any(repeat<1) or not np.all(repeat==np.rint(repeat)):
                raise ValueError('Invalid repeat')
            matrix = np.diag(repeat)
        P, det = validate_matrix(matrix)
        choice = evaluate_matrix_choice(self,[pair],P)
        if choice.min_al_image_distance_A < min_image_distance-1e-8:
            raise ValueError('Simulation cell too small for requested Al-image separation')
        host = make_supercell(self.atoms,P,wrap=True)
        i,j,*shift = pair
        targets = [self.pos[i], self.pos[j]+np.asarray(shift)@self.cell]
        al = []
        for target in targets:
            _, d = find_mic(host.positions-target,host.cell,pbc=True)
            match = np.flatnonzero((d<1e-6)&(host.numbers==14))
            if len(match)!=1: raise ValueError('Al mapping failed')
            al.append(int(match[0]))
        if al[0]==al[1]: raise ValueError('Al images alias in simulation cell')
        host.numbers[al]=13
        ii,jj,ss=neighbor_list('ijS',host,self.config.r_bond_to)
        z=host.numbers; t=np.isin(z,[13,14]); o=z==8
        if not np.all(np.bincount(ii[t[ii]&o[jj]],minlength=len(host))[t]==4):
            raise ValueError('Invalid T-O connectivity')
        if not np.all(np.bincount(ii[o[ii]&t[jj]],minlength=len(host))[o]==2):
            raise ValueError('Invalid O-T connectivity')
        if np.any(np.bincount(ii[o[ii]&(z[jj]==13)],minlength=len(host))>1):
            raise ValueError('Periodic Al-O-Al in simulation cell')
        host+=Atoms(self.config.metal,positions=[metal_position]); host.wrap(eps=0)
        if len(host)!=det*len(self.atoms)+1: raise ValueError('Incorrect atom count')
        host.info.update(al_indices=al,primitive_pair=list(map(int,pair)),metal_index=len(host)-1)
        return host
