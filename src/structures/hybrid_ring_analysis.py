"""Optional ZSE ring classification for analysis only, not used by hybrid generation."""
import numpy as np
import pandas as pd
from collections import defaultdict
import contextlib, io
from ase.neighborlist import neighbor_list
T_O_CUTOFF=2.1
MAX_RING_SIZE=12
RING_VALIDATION='goetzke'

def get_t_o_connectivity(atoms,bond_cutoff=2.1):
    result=defaultdict(set)
    i,j,S=neighbor_list('ijS',atoms,bond_cutoff)
    for a,b,s in zip(i,j,S):
        if atoms.numbers[a]==14 and atoms.numbers[b]==8:
            result[int(a)].add((int(b),tuple(map(int,s))))
    return result

def periodic_t_graph(atoms, bond_cutoff=T_O_CUTOFF):
    oxygen_neighbors = defaultdict(set)
    for i, neighbors in get_t_o_connectivity(atoms, bond_cutoff).items():
        for o, S in neighbors:
            oxygen_neighbors[o].add((i, tuple(-np.asarray(S))))
    graph = defaultdict(set)
    for o, neighbors in oxygen_neighbors.items():
        if len(neighbors) != 2:
            raise ValueError(f"O {o}: expected 2 T neighbors, found {len(neighbors)}")
        (i, Si), (j, Sj) = sorted(neighbors)
        shift = np.asarray(Sj) - Si
        graph[i].add((j, tuple(shift)))
        graph[j].add((i, tuple(-shift)))
    return graph


def validate_ring(nodes, graph):
    if len(set(nodes)) != len(nodes):
        raise ValueError("Repeated periodic node in ring")
    for a, b in zip(nodes, nodes[1:] + nodes[:1]):
        shift = tuple(np.asarray(b[1:]) - a[1:])
        if (b[0], shift) not in graph[a[0]]:
            raise ValueError(f"Invalid ZSE ring edge {a} -> {b}")

from zse.rings import atoms_to_graph, goetzke, vertex


def get_zse_periodic_rings(
    atoms, anchor, graph,
    max_ring=MAX_RING_SIZE,
    validation=RING_VALIDATION,
    tolerance=1e-3
):
    """Map ZSE graph paths onto the original primitive periodic graph."""

    cell = atoms.cell.array
    inv_cell = np.linalg.inv(cell)
    positions = atoms.positions.copy()

    n_atoms = len(atoms)
    anchor = int(anchor)

    zse_graph, large_atoms, repeat = atoms_to_graph(
        atoms.copy(), anchor, max_ring * 2
    )

    root_index = next(
        atom.index for atom in large_atoms
        if atom.tag == anchor
    )
    with contextlib.redirect_stdout(io.StringIO()):
        paths = goetzke(zse_graph, root_index, max_ring * 2)

    if validation == "vertex":
        paths = vertex(paths)
    elif validation not in (None, "goetzke"):
        raise ValueError(f"Unsupported validation: {validation}")

    root = (anchor, 0, 0, 0)
    root_position = large_atoms.positions[root_index]

    # Map each ZSE atom to its primitive index and lattice image.
    node_map = {}

    for atom in large_atoms:

        primitive_index = int(atom.tag) % n_atoms

        if atom.number != atoms.numbers[primitive_index]:
            raise ValueError("ZSE atom index mapping failed")

        displacement = atom.position - root_position

        reference_displacement = (
            positions[primitive_index] - positions[anchor]
        )

        delta = displacement - reference_displacement

        shift = np.rint(delta @ inv_cell).astype(int)

        error = np.linalg.norm(delta - shift @ cell)

        if error > tolerance:
            raise ValueError(
                f"Periodic mapping error at atom {atom.index}: "
                f"{error:.6f} Å"
            )

        node_map[atom.index] = (
            primitive_index, *map(int, shift)
        )

    rings = set()

    for path in paths:

        path = list(map(int, path))

        if path[0] == path[-1]:
            path = path[:-1]

        nodes = [
            node_map[idx] for idx in path
            if large_atoms.numbers[idx] == 14
        ]

        k = nodes.index(root)
        nodes = nodes[k:] + nodes[:k]

        validate_ring(nodes, graph)

        forward = tuple(nodes)
        reverse = (root, *reversed(nodes[1:]))

        rings.add(min(forward, reverse))

    return sorted(rings, key=lambda r: (len(r), r))


def ring_arrangement_label(n, k):
    return {(4, 2): "4MR diagonal", (6, 2): "6MR meta", (6, 3): "6MR para"}.get((n, k), f"{n}MR 1,{k+1}")


def classify_al_pair(pair, rings):
    target = tuple(map(int, pair[1:]))
    arrangements = set()
    for ring in rings:
        if target in ring:
            n, k = len(ring), ring.index(target)
            arrangements.add((n, min(k, n-k)))
    return sorted(arrangements)


def classify_framework_pairs(atoms, pairs, max_ring=MAX_RING_SIZE, validation=RING_VALIDATION):
    graph = periodic_t_graph(atoms)
    cache, records = {}, []
    for row in pairs.itertuples():
        anchor = int(row.pair[0])
        if anchor not in cache:
            cache[anchor] = get_zse_periodic_rings(atoms, anchor, graph, max_ring, validation)
        arrangements = classify_al_pair(row.pair, cache[anchor])
        labels = [ring_arrangement_label(n, k) for n, k in arrangements]
        if any(k == 1 for n, k in arrangements):
            raise ValueError("Adjacent Al pair escaped Lowenstein filter")
        records.append(dict(ring_arrangements=arrangements, ring_labels=labels, primary_arrangement=labels[0] if labels else "No shared ring detected", primary_ring=arrangements[0][0] if arrangements else np.nan, primary_separation=arrangements[0][1] if arrangements else np.nan))
    return pd.concat([pairs.reset_index(drop=True), pd.DataFrame(records, columns=["ring_arrangements", "ring_labels", "primary_arrangement", "primary_ring", "primary_separation"])], axis=1)

def get_ring_references(gen, pair, arrangement, displacement=1.0):

    if arrangement is None:
        return []

    n_ring, separation = arrangement

    i, j, *S = pair

    graph = periodic_t_graph(gen.atoms)

    rings = get_zse_periodic_rings(
        gen.atoms, i, graph
    )

    target = (j, *S)

    keys1, keys2 = gen.oxygen_keys(pair)

    associated_keys = {
        (o, *s) for o, s in keys1 + keys2
    }

    references = []

    for ring in rings:

        if len(ring) != n_ring or target not in ring:
            continue

        k = ring.index(target)

        if min(k, n_ring - k) != separation:
            continue

        ring_oxygen_keys = []

        for a, b in zip(ring, ring[1:] + ring[:1]):

            a_idx, *a_shift = a
            b_idx, *b_shift = b

            oa = {
                (o, *tuple(np.asarray(s) + a_shift))
                for o, s in gen.connectivity[a_idx]
            }

            ob = {
                (o, *tuple(np.asarray(s) + b_shift))
                for o, s in gen.connectivity[b_idx]
            }

            shared = oa & ob

            if len(shared) != 1:
                raise ValueError("Expected one bridging oxygen")

            ring_oxygen_keys.append(next(iter(shared)))

        selected_keys = [
            key for key in ring_oxygen_keys
            if key in associated_keys
        ]

        O = np.array([
            gen.pos[o] + np.asarray(s) @ gen.cell
            for o, *s in selected_keys
        ])

        if len(O) < 3:
            continue

        center = O.mean(axis=0)

        _, _, vh = np.linalg.svd(
            O - center, full_matrices=False
        )

        normal = vh[-1]

        ring_id = len(references) // 3

        for name, offset in [
            ("Centre", 0),
            ("Side +", displacement),
            ("Side -", -displacement)
        ]:

            references.append({
                "reference": f"Ring {ring_id}: {name}",
                "position": center + offset * normal,
                "ring_oxygens": O,
                "normal": normal
            })

    return references
