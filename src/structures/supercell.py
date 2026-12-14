"""Select diagonal periodic simulation cells for isolated Al-pair complexes.

All pair coordinates must be unwrapped in the primitive-cell convention used
by HybridCationGenerator. The intended intrapair separation is NOT excluded
by a minimum-image shortcut; only the zero translation is excluded explicitly.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
from ase.geometry import minkowski_reduce


@dataclass(frozen=True)
class SupercellChoice:
    repeat: tuple
    n_cells: int
    shortest_translation_A: float
    min_al_image_distance_A: float


def pair_vector(gen, pair):
    i, j, *shift = map(int, pair)
    return gen.pos[j] + np.asarray(shift) @ gen.cell - gen.pos[i]


def _translations_within(cell, offset, radius):
    """Enumerate every lattice shift n with |offset+n@cell| <= radius.

    Reciprocal-vector bounds are valid even for nonorthogonal cells.
    """
    inv = np.linalg.inv(cell)
    f = np.asarray(offset) @ inv
    bounds = radius * np.linalg.norm(inv, axis=0)
    lo = np.ceil(-f - bounds - 1e-10).astype(int)
    hi = np.floor(-f + bounds + 1e-10).astype(int)
    return np.array(list(product(*(range(a, b+1) for a,b in zip(lo,hi)))), dtype=int).reshape(-1,3)


def shortest_translation(cell):
    reduced, _ = minkowski_reduce(np.asarray(cell, float), pbc=True)
    return float(np.linalg.norm(reduced, axis=1).min())


def al_image_distance(cell, vector, shortest=None):
    """Exact closest Al-Al distance across DIFFERENT defect replicas."""
    cell = np.asarray(cell, float)
    vector = np.asarray(vector, float)
    best = shortest_translation(cell) if shortest is None else float(shortest)
    # Same-Al images give the initial upper bound. Cross-Al images can
    # improve it; +vector and -vector give identical minima by inversion.
    shifts = _translations_within(cell, vector, best)
    shifts = shifts[np.any(shifts != 0, axis=1)]
    if len(shifts):
        best = min(best, float(np.linalg.norm(vector + shifts @ cell, axis=1).min()))
    return best


def evaluate_supercell(gen, pairs, repeat):
    repeat = tuple(repeat)
    if len(repeat)!=3 or any(int(x)!=x or x<1 for x in repeat):
        raise ValueError('repeat must contain three positive integers')
    repeat = tuple(map(int, repeat))
    cell = np.diag(repeat) @ gen.cell
    shortest = shortest_translation(cell)
    minimum = min((al_image_distance(cell, pair_vector(gen,p), shortest) for p in pairs), default=shortest)
    return SupercellChoice(repeat, int(np.prod(repeat)), shortest, minimum)


def select_supercell(gen, pairs, min_distance=10., max_repeat=8, min_repeat=(1,1,1)):
    """Smallest-volume diagonal repeat satisfying all supplied Al pairs.

    Ties prefer larger worst-case image separation, then lexicographic order.
    max_repeat is a search bound, not permission to return an invalid cell.
    """
    if not np.isfinite(min_distance) or min_distance<=0:
        raise ValueError('min_distance must be positive and finite')
    pairs = [tuple(map(int,p)) for p in pairs]
    # Also permit a single pair via select_supercell(gen, [pair]).
    if len(min_repeat)!=3 or any(int(x)!=x or x<1 for x in min_repeat):
        raise ValueError('invalid min_repeat')
    if int(max_repeat)!=max_repeat or max_repeat<max(min_repeat):
        raise ValueError('invalid max_repeat')
    min_repeat=tuple(map(int,min_repeat)); max_repeat=int(max_repeat)
    vectors = [pair_vector(gen,p) for p in pairs]
    options = sorted(product(*(range(x,max_repeat+1) for x in min_repeat)), key=lambda r:(int(np.prod(r)),r))
    best = None
    for repeat in options:
        volume = int(np.prod(repeat))
        if best is not None and volume>best.n_cells:
            break
        cell = np.diag(repeat) @ gen.cell
        if np.linalg.norm(cell,axis=1).min()<min_distance-1e-8:
            continue
        shortest = shortest_translation(cell)
        if shortest<min_distance-1e-8:
            continue
        minimum = shortest
        for vector in vectors:
            minimum = min(minimum,al_image_distance(cell,vector,shortest))
            if minimum<min_distance-1e-8:
                break
        if minimum<min_distance-1e-8:
            continue
        choice = SupercellChoice(repeat,volume,shortest,minimum)
        if best is None or minimum>best.min_al_image_distance_A+1e-8:
            best=choice
    if best is None:
        raise ValueError(f'No diagonal repeat up to {max_repeat} satisfies {min_distance:g} Å for {len(pairs)} pairs')
    return best
