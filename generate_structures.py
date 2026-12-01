"""Batch-generate symmetry-distinct M+/M2+ vector seeds with searchable metadata.

Install in scripts/generate_structures.py; run from the repository root:
    python scripts/generate_structures.py --config configs/structure_generation.yaml
    python scripts/generate_structures.py --frameworks CHA FAU --species m2plus

Requires src.structures.mplus.MPlusGenerator and m2plus.M2PlusGenerator
from the preceding refactor, plus ASE, spglib, ZSE, numpy and pandas.
"""
import argparse
import csv
import io
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ase.io.trajectory import Trajectory
from ase.geometry import find_mic

from src.structures.m2plus import M2PlusGenerator
from src.structures.mplus import MPlusGenerator

LOG = logging.getLogger("zeolite_generation")

# Stable schema across the entire batch (CSV's complex fields are JSON encoded).
SITE_FIELDS = [
    "site_id", "framework", "site_type", "metal", "formal_metal_charge", "n_framework_atoms",
    "n_atoms", "n_t_sites", "si_al_ratio", "t_label_source", "al_indices", "al_t_labels", "al1_index",
    "al2_index", "al1_t_label", "al2_t_label", "al_configuration_id",
    "al_configuration_multiplicity", "al_al_distance_A", "al_graph_distance",
    "al1_ring_sizes", "al2_ring_sizes", "al1_ring_ids", "al2_ring_ids",
    "shared_ring_sizes", "shared_ring_ids", "shared_6mr_arrangements",
    "metal_index", "metal_frac_coords", "metal_cart_coords_A", "anchor_al_index",
    "anchor_al_t_label", "anchor_oxygen_indices", "seed_index", "equivalent_seed_indices",
    "seed_symmetry_degeneracy", "cu_al_distances_A", "metal_al_distances_A",
    "min_metal_al_A", "max_metal_al_A", "min_metal_O_A", "min_metal_Si_A",
    "min_metal_T_A", "metal_O_distances_nearest6_A", "metal_O_coordination_number",
    "coordinating_oxygen_indices", "coordinating_oxygen_distances_A",
    "n_coordinating_oxygens_adjacent_to_Al", "coordinating_oxygen_adjacent_al",
    "nearest_ring_size", "nearest_ring_id", "nearest_ring_center_distance_A",
    "nearby_ring_sizes", "metal_O_clash", "metal_Si_clash", "geometry_warning",
    "min_cell_vector_A", "approx_min_metal_image_distance_A", "structure_file",
    "structure_index", "generation_method",
]
FRAMEWORK_FIELDS = [
    "framework", "status", "error", "n_atoms_primitive", "n_T_sites", "n_Si", "n_O",
    "cell_a_A", "cell_b_A", "cell_c_A", "cell_volume_A3", "n_distinct_T_labels",
    "t_site_label_multiplicities", "t_label_source", "ring_definition", "ring_sizes", "total_rings", "rings_by_size",
    "n_raw_al_pairs", "n_unique_al_pairs", "n_lowenstein_invalid_pairs",
    "n_distance_invalid_pairs", "n_valid_unique_al_pairs", "valid_al_pair_multiplicity_sum",
    "n_unique_single_al_sites", "single_al_multiplicity_sum",
    "m2plus_raw_vector_seeds_per_metal", "m2plus_unique_vector_seeds_per_metal",
    "mplus_raw_vector_seeds_per_metal", "mplus_unique_vector_seeds_per_metal",
    "m2plus_metals", "mplus_metals", "m2plus_total_structures", "mplus_total_structures",
]


def jsonfield(value):
    return json.dumps(value, separators=(",", ":"), default=lambda x: x.item() if isinstance(x, np.generic) else str(x))


def _edge_graph(gen):
    """Periodic T--O--T bonds; directed edges carry integer unit-cell shifts.

    Using O-mediated images rather than a T--T MIC is necessary in small
    primitive cells, where two T atoms may share more than one periodic bond.
    """
    fw = gen.framework
    adjacency = defaultdict(set)
    for o, tlist in gen.o_t_neighbors.items():
        if len(tlist) != 2:
            raise ValueError(f"O index {o} has {len(tlist)} bonded T atoms (expected 2)")
        a, b = sorted(map(int, tlist))
        # Coordinates of the nearest image of O relative to each T atom.
        # MIC Cartesian bond vectors also handle non-orthogonal primitive cells.
        vec_a = fw.get_distance(a, o, mic=True, vector=True)
        vec_b = fw.get_distance(b, o, mic=True, vector=True)
        inv_cell = np.linalg.inv(fw.cell.array)
        sh_a = np.rint((vec_a - (fw.positions[o] - fw.positions[a])) @ inv_cell).astype(int)
        sh_b = np.rint((vec_b - (fw.positions[o] - fw.positions[b])) @ inv_cell).astype(int)
        shift = tuple((sh_a - sh_b).tolist())
        adjacency[a].add((b, shift))
        adjacency[b].add((a, tuple(-v for v in shift)))
    return {k: sorted(v) for k, v in adjacency.items()}


def _canonical_ring(states):
    """Make a contractible periodic ring invariant to starting atom/orientation/translation."""
    n = len(states)
    candidates = []
    for direction in (states, list(reversed(states))):
        for k in range(n):
            seq = direction[k:] + direction[:k]
            origin = np.asarray(seq[0][1], dtype=int)
            canonical = tuple((t, *tuple(np.asarray(sh, dtype=int) - origin)) for t, sh in seq)
            candidates.append(canonical)
    return min(candidates)


def enumerate_rings(gen, sizes):
    """Enumerate simple, chordless, contractible T-rings up to max(sizes).

    Periodic-image-aware graph cycles, rather than crystallographic 'strong rings'
    or the ZSE Goetzke ring definition. Record this definition in the CSV.
    """
    sizes = set(map(int, sizes))
    if not sizes:
        return [], {}, {}
    max_size = max(sizes)
    adjacency = _edge_graph(gen)
    all_rings = {}
    fw = gen.framework
    cell = fw.cell.array

    def bonded(state1, state2):
        a, sha = state1
        b, shb = state2
        delta = tuple(np.asarray(shb) - np.asarray(sha))
        return (b, delta) in adjacency[a]

    def dfs(start, path):
        t, shift = path[-1]
        if len(path) > max_size:
            return
        for nxt, edge_shift in adjacency[t]:
            new_shift = tuple(np.asarray(shift) + np.asarray(edge_shift))
            dest = (nxt, new_shift)
            if dest == path[0]:
                n = len(path)
                if n not in sizes or n < 3:
                    continue
                # A chordless/induced cycle of periodic T-site vertices.
                if any(bonded(path[i], path[j]) for i in range(n) for j in range(i + 2, n)
                       if not (i == 0 and j == n - 1)):
                    continue
                key = _canonical_ring(path)
                all_rings.setdefault(key, key)
            elif dest not in path and len(path) < max_size:
                # A new vertex may connect to the starting vertex to close
                # the ring. However, bonds to *other* earlier vertices are
                # chords and allow pruning. Don't continue a path if it already
                # closes a ring: extending it would make that bond a chord.
                has_chord = any(bonded(dest, prior) for prior in path[1:-1])
                closes_ring = bonded(dest, path[0])
                if not has_chord and (not closes_ring or len(path) + 1 in sizes):
                    dfs(start, path + [dest])

    for start in gen.t_indices:
        dfs(start, [(int(start), (0, 0, 0))])

    rings = []
    by_t = defaultdict(list)
    by_pair = defaultdict(list)
    for idx, ring in enumerate(sorted(all_rings.values(), key=lambda r: (len(r), r))):
        # We retain periodic images in coordinates but label a ring by index.
        coords = np.asarray([fw.positions[item[0]] + np.asarray(item[1:]) @ cell
                             for item in ring], dtype=float)
        centre = coords.mean(axis=0)
        t_seq = tuple(int(state[0]) for state in ring)
        record = {"id": f"R{idx:05d}", "size": len(ring), "t_indices": t_seq,
                  "center": centre}
        rings.append(record)
        for t in set(t_seq):
            by_t[t].append(record)
        unique_t = sorted(set(t_seq))
        for i, a in enumerate(unique_t):
            for b in unique_t[i + 1:]:
                by_pair[(a, b)].append(record)
    return rings, dict(by_t), dict(by_pair)


def make_t_labels(gen):
    """T1/T2/... labels derived from symmetry orbits in the chosen primitive cell.

    These are GENERATED orbit labels; not guaranteed to match official IZA CIF
    T-site labels (which can be lost during spglib primitive reduction).
    """
    labels = {}
    multiplicity = {}
    for i, entry in enumerate(gen.unique_single_al_sites(), 1):
        t = int(entry["al_index"])
        orbit = {mapping[t] for mapping in gen.symmetry_maps}
        for j in orbit:
            labels[j] = f"T{i}"
        multiplicity[f"T{i}"] = len(orbit)
    return labels, multiplicity


def t_graph_distances(gen, pair):
    """Shortest T--T bond distance in the quotient connectivity graph."""
    from collections import deque
    a, b = tuple(map(int, pair))
    adj = getattr(gen, "_batch_t_graph", None)
    if adj is None:
        adj = _edge_graph(gen)
    todo = deque([(a, 0)])
    seen = {a}
    while todo:
        t, depth = todo.popleft()
        if t == b:
            return depth
        for nbr, _ in adj.get(t, []):
            if nbr not in seen:
                seen.add(nbr)
                todo.append((nbr, depth + 1))
    return None


def ring_metadata(al_indices, by_t, by_pair):
    als = tuple(map(int, al_indices))
    one = by_t.get(als[0], [])
    two = by_t.get(als[1], []) if len(als) == 2 else []
    shared = by_pair.get(tuple(sorted(als)), []) if len(als) == 2 else []
    arrangements = set()
    for ring in shared:
        if ring["size"] != 6:
            continue
        ids = ring["t_indices"]
        # For supercell rings with repeated primitive indices, calculate
        # shortest separation over all occurrences.
        positions_a = [i for i, t in enumerate(ids) if t == als[0]]
        positions_b = [i for i, t in enumerate(ids) if t == als[1]]
        for a in positions_a:
            for b in positions_b:
                diff = min(abs(a-b), 6-abs(a-b))
                arrangements.add({1: "ortho", 2: "meta", 3: "para"}.get(diff, "other"))
    return {
        "al1_ring_sizes": sorted(set(r["size"] for r in one)),
        "al2_ring_sizes": sorted(set(r["size"] for r in two)),
        "al1_ring_ids": [r["id"] for r in one],
        "al2_ring_ids": [r["id"] for r in two],
        "shared_ring_sizes": sorted(set(r["size"] for r in shared)),
        "shared_ring_ids": [r["id"] for r in shared],
        "shared_6mr_arrangements": sorted(arrangements),
    }


def site_metadata(gen, atoms, seed_row, al_indices, label_map, ring_data,
                  rings, geometry, type_name, metal, config_id, multiplicity,
                  filepath, structure_index, graph_distance):
    indices = tuple(map(int, al_indices))
    metal_index = len(atoms) - 1
    oxygen_ids = np.array([a.index for a in atoms if a.symbol == "O"], dtype=int)
    silicon_ids = np.array([a.index for a in atoms if a.symbol == "Si"], dtype=int)
    t_ids = np.array([a.index for a in atoms if a.symbol in {"Si", "Al"}], dtype=int)
    o_dist = atoms.get_distances(metal_index, oxygen_ids, mic=True)
    si_dist = atoms.get_distances(metal_index, silicon_ids, mic=True)
    t_dist = atoms.get_distances(metal_index, t_ids, mic=True)
    al_dist = [float(atoms.get_distance(metal_index, i, mic=True)) for i in indices]
    cutoff = float(geometry["coordination_cutoff_A"])
    co_mask = o_dist <= cutoff
    co_o_ids = oxygen_ids[co_mask]
    co_o_dist = o_dist[co_mask]
    closest_indices = np.argsort(o_dist)[:6]
    nearest_ring = None
    nearest_d = np.inf
    near_sizes = set()
    near_cutoff = float(gen.config["analysis"]["metal_ring_center_cutoff_A"])
    if rings:
        _, ring_distances = find_mic(np.asarray([r["center"] for r in rings]) -
                atoms.positions[metal_index], atoms.cell, atoms.pbc)
        nearest_index = int(np.argmin(ring_distances))
        nearest_ring = rings[nearest_index]
        nearest_d = float(ring_distances[nearest_index])
        near_sizes = {int(r["size"]) for r, d in zip(rings, ring_distances) if d <= near_cutoff}
    n_al_adj = sum(any(o in gen.t_o_neighbors[a] for a in indices) for o in co_o_ids)
    adj_al_counts = [sum(o in gen.t_o_neighbors[a] for a in indices) for o in co_o_ids]
    clash_o = float(o_dist.min()) < float(geometry["min_metal_O_A"])
    clash_si = float(si_dist.min()) < float(geometry["min_metal_Si_A"])
    seed_idx = int(seed_row["seed_index"])
    atom_frac = atoms.get_scaled_positions(wrap=True)[metal_index]
    sym = int(seed_row["symmetry_degeneracy"])
    ids = [int(x) for x in indices]
    al_spacing = float(atoms.get_distance(*ids, mic=True)) if len(ids) == 2 else None
    uid = f"{gen.framework_code}_{type_name}_{metal}_{config_id.split('_')[-1]}_s{seed_idx:02d}"
    translations = np.asarray([i * atoms.cell.array[0] + j * atoms.cell.array[1] +
                               k * atoms.cell.array[2] for i in (-1, 0, 1)
                               for j in (-1, 0, 1) for k in (-1, 0, 1)
                               if (i, j, k) != (0, 0, 0)])
    min_image_distance = float(np.linalg.norm(translations, axis=1).min())
    row = {
        "site_id": uid, "framework": gen.framework_code, "site_type": type_name,
        "metal": metal, "formal_metal_charge": 2 if type_name == "m2plus" else 1,
        "n_framework_atoms": len(gen.framework), "n_atoms": len(atoms),
        "n_t_sites": len(gen.t_indices), "t_label_source": "generated_symmetry_orbits",
        "si_al_ratio": (len(gen.t_indices) - len(ids)) / len(ids),
        "al_indices": ids, "al_t_labels": [label_map[i] for i in ids],
        "al1_index": ids[0], "al2_index": ids[1] if len(ids) == 2 else None,
        "al1_t_label": label_map[ids[0]], "al2_t_label": label_map[ids[1]] if len(ids) == 2 else None,
        "al_configuration_id": config_id, "al_configuration_multiplicity": int(multiplicity),
        "al_al_distance_A": al_spacing, "al_graph_distance": graph_distance,
        **ring_data, "metal_index": metal_index,
        "metal_frac_coords": np.asarray(atom_frac).round(7).tolist(),
        "metal_cart_coords_A": atoms.positions[metal_index].round(7).tolist(),
        "anchor_al_index": int(seed_row["anchor_al"]),
        "anchor_al_t_label": label_map[int(seed_row["anchor_al"])],
        "anchor_oxygen_indices": [int(x) for x in seed_row["oxygen_pair"]],
        "seed_index": seed_idx,
        "equivalent_seed_indices": [int(x) for x in seed_row["equivalent_seed_indices"]],
        "seed_symmetry_degeneracy": sym,
        "cu_al_distances_A": al_dist if metal == "Cu" else None,
        "metal_al_distances_A": al_dist,
        "min_metal_al_A": min(al_dist), "max_metal_al_A": max(al_dist),
        "min_metal_O_A": float(o_dist.min()), "min_metal_Si_A": float(si_dist.min()),
        "min_metal_T_A": float(t_dist.min()),
        "metal_O_distances_nearest6_A": np.sort(o_dist)[:6].round(5).tolist(),
        "metal_O_coordination_number": int(co_mask.sum()),
        "coordinating_oxygen_indices": co_o_ids.tolist(),
        "coordinating_oxygen_distances_A": co_o_dist.round(5).tolist(),
        "n_coordinating_oxygens_adjacent_to_Al": int(n_al_adj),
        "coordinating_oxygen_adjacent_al": adj_al_counts,
        "nearest_ring_size": int(nearest_ring["size"]) if nearest_ring else None,
        "nearest_ring_id": nearest_ring["id"] if nearest_ring else None,
        "nearest_ring_center_distance_A": nearest_d if nearest_ring else None,
        "nearby_ring_sizes": sorted(near_sizes),
        "metal_O_clash": bool(clash_o), "metal_Si_clash": bool(clash_si),
        "geometry_warning": bool(clash_o or clash_si or not co_mask.any()),
        "min_cell_vector_A": float(min(np.linalg.norm(atoms.cell.array, axis=1))),
        "approx_min_metal_image_distance_A": min_image_distance,
        "structure_file": str(filepath), "structure_index": int(structure_index),
        "generation_method": "Al-O vector addition; Al-decorated spglib symmetry",
    }
    return row


def serialize(row):
    return {k: jsonfield(v) if isinstance(v, (list, tuple, dict, np.ndarray)) else
            (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}


def write_batch(gen, type_name, metal, group_table, rings, by_t, by_pair,
                label_map, out_root, writer, settings, counters):
    filepath = out_root / type_name / f"{gen.framework_code}_{metal}.traj"
    filepath.parent.mkdir(parents=True, exist_ok=True)
    save = bool(settings["output"].get("save_structures", True))
    traj = Trajectory(str(filepath) + ".tmp", "w") if save else None
    buffer = io.StringIO()
    buffer_writer = csv.DictWriter(buffer, SITE_FIELDS)
    count = 0
    raw_count = 0
    try:
        for entry in group_table.itertuples():
            if type_name == "m2plus":
                indices = tuple(map(int, entry.al_pair))
                config_id = entry.pair_id
                multiplicity = entry.multiplicity
            else:
                indices = (int(entry.al_index),)
                config_id = entry.site_id
                multiplicity = entry.multiplicity
            seeds_df, atoms_list = gen.vector_seed_table(indices, metal, True,
                    float(gen.position_tol), **({"pair_id": config_id} if type_name == "m2plus"
                                                    else {"site_id": config_id}))
            raw_count += 6 * len(indices)
            ring_data = ring_metadata(indices, by_t, by_pair)
            graph_distance = t_graph_distances(gen, indices) if len(indices) == 2 else None
            for _, (seed_row, atoms) in enumerate(zip(seeds_df.to_dict("records"), atoms_list)):
                geom_cfg = settings["analysis"]["geometry"]
                geom = geom_cfg.get(metal, geom_cfg["default"])
                row = site_metadata(gen, atoms, seed_row, indices, label_map, ring_data,
                        rings, geom, type_name, metal, config_id, multiplicity, filepath,
                        count, graph_distance)
                if save:
                    atoms.info = {
                        "site_id": row["site_id"], "framework": gen.framework_code,
                        "metal": metal, "site_type": type_name,
                        "al_configuration_id": config_id,
                    }
                    traj.write(atoms)
                buffer_writer.writerow(serialize(row))
                count += 1
        if traj:
            traj.close()
            Path(str(filepath) + ".tmp").replace(filepath)
        buffer.seek(0)
        writer.writerows(csv.DictReader(buffer))
    except Exception:
        if traj:
            traj.close()
        Path(str(filepath) + ".tmp").unlink(missing_ok=True)
        raise
    counters[type_name] += count
    return raw_count, count


def analyse_framework(config, code, type_filter, writer_m2, writer_m1, struct_root):
    # One framework load/one graph ring computation. Each species generator
    # will then load its own framework for site generation.
    base = M2PlusGenerator(config)
    base.load_framework(code)
    fw = base.framework
    labels, label_counts = make_t_labels(base)
    base._batch_t_graph = _edge_graph(base)
    rings, by_t, by_pair = enumerate_rings(base, config["analysis"]["ring_sizes"])
    counts = Counter(r["size"] for r in rings)
    row = {k: None for k in FRAMEWORK_FIELDS}
    row.update({
        "framework": code, "status": "ok", "error": "",
        "n_atoms_primitive": len(fw), "n_T_sites": len(base.t_indices),
        "n_Si": sum(a.symbol == "Si" for a in fw),
        "n_O": sum(a.symbol == "O" for a in fw),
        "cell_a_A": float(np.linalg.norm(fw.cell.array[0])),
        "cell_b_A": float(np.linalg.norm(fw.cell.array[1])),
        "cell_c_A": float(np.linalg.norm(fw.cell.array[2])),
        "cell_volume_A3": float(fw.get_volume()),
        "n_distinct_T_labels": len(label_counts),
        "t_label_source": "generated_symmetry_orbits",
        "ring_definition": "contractible_chordless_T_graph_cycles",
        "t_site_label_multiplicities": label_counts,
        "ring_sizes": sorted(counts), "total_rings": len(rings),
        "rings_by_size": dict(sorted(counts.items())),
    })
    pairs = base.enumerate_pairs()
    row.update({
        "n_raw_al_pairs": len(base.t_indices) * (len(base.t_indices) - 1) // 2,
        "n_unique_al_pairs": len(pairs),
        "n_lowenstein_invalid_pairs": int((~pairs.lowenstein_valid).sum()),
        "n_distance_invalid_pairs": int((~pairs.within_cutoff).sum()),
        "n_valid_unique_al_pairs": int(pairs.valid.sum()),
        "valid_al_pair_multiplicity_sum": int(pairs.loc[pairs.valid, "multiplicity"].sum()),
    })
    single = MPlusGenerator(config)
    single.load_framework(code)
    single._batch_t_graph = base._batch_t_graph
    single_sites = single.enumerate_al_sites()
    row["n_unique_single_al_sites"] = len(single_sites)
    row["single_al_multiplicity_sum"] = int(single_sites.multiplicity.sum())
    counters = Counter()
    if type_filter in ("both", "m2plus") and config["species"]["M2+"]["enabled"]:
        row["m2plus_metals"] = config["species"]["M2+"]["metals"]
        valid = pairs[pairs.valid]
        for metal in config["species"]["M2+"]["metals"]:
            raw, unique = write_batch(base, "m2plus", metal, valid, rings, by_t, by_pair,
                    labels, struct_root, writer_m2, config, counters)
            row["m2plus_raw_vector_seeds_per_metal"] = raw
            row["m2plus_unique_vector_seeds_per_metal"] = unique
            LOG.info("  m2plus %-2s: %d seeds", metal, unique)
    if type_filter in ("both", "mplus") and config["species"]["M+"]["enabled"]:
        row["mplus_metals"] = config["species"]["M+"]["metals"]
        for metal in config["species"]["M+"]["metals"]:
            raw, unique = write_batch(single, "mplus", metal, single_sites, rings, by_t, by_pair,
                    labels, struct_root, writer_m1, config, counters)
            row["mplus_raw_vector_seeds_per_metal"] = raw
            row["mplus_unique_vector_seeds_per_metal"] = unique
            LOG.info("  mplus  %-2s: %d seeds", metal, unique)
    row["m2plus_total_structures"] = counters["m2plus"]
    row["mplus_total_structures"] = counters["mplus"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/structure_generation.yaml")
    parser.add_argument("--frameworks", nargs="*", help="Subset of configured framework codes")
    parser.add_argument("--species", choices=("mplus", "m2plus", "both"), default="both")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.frameworks:
        config["frameworks"]["codes"] = args.frameworks
    summary_root = Path(config["output"]["summary_directory"])
    structure_root = Path(config["output"]["structure_directory"])
    summary_root.mkdir(parents=True, exist_ok=True)
    structure_root.mkdir(parents=True, exist_ok=True)
    paths = {"m2plus": summary_root / "m2plus.csv", "mplus": summary_root / "mplus.csv",
             "framework": summary_root / "framework_summary.csv"}
    with (paths["m2plus"].open("w", newline="") as f2,
          paths["mplus"].open("w", newline="") as f1,
          paths["framework"].open("w", newline="") as ff):
        w2, w1 = csv.DictWriter(f2, SITE_FIELDS), csv.DictWriter(f1, SITE_FIELDS)
        wf = csv.DictWriter(ff, FRAMEWORK_FIELDS)
        w2.writeheader(); w1.writeheader(); wf.writeheader()
        for code in config["frameworks"]["codes"]:
            LOG.info("Generating %s", code)
            try:
                row = analyse_framework(config, code, args.species, w2, w1, structure_root)
                wf.writerow(serialize(row))
                f2.flush(); f1.flush(); ff.flush()
                LOG.info("  TOTAL: M2+ %s / M+ %s", row["m2plus_total_structures"], row["mplus_total_structures"])
            except Exception as exc:
                LOG.exception("Failed %s: %s", code, exc)
                wf.writerow({"framework": code, "status": "failed", "error": repr(exc)})
                ff.flush()
    LOG.info("Finished. Summaries in %s", summary_root)


if __name__ == "__main__":
    main()
