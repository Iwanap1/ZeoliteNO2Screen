from __future__ import annotations

import argparse
import ast
import csv
import json
import logging
import math
from collections import Counter, OrderedDict
from pathlib import Path

from ase.io.trajectory import Trajectory
from pymongo import UpdateOne

from src.db import DB, pack_atoms, unpack_atoms, utcnow

LOG = logging.getLogger("zeolite_migration")
JSON_FIELDS = {
    "al_indices", "al_t_labels", "al1_ring_sizes", "al2_ring_sizes", "al1_ring_ids", "al2_ring_ids",
    "shared_ring_sizes", "shared_ring_ids", "shared_6mr_arrangements", "metal_frac_coords",
    "metal_cart_coords_A", "anchor_oxygen_indices", "equivalent_seed_indices", "cu_al_distances_A",
    "metal_al_distances_A", "metal_O_distances_nearest6_A", "coordinating_oxygen_indices",
    "coordinating_oxygen_distances_A", "coordinating_oxygen_adjacent_al", "nearby_ring_sizes",
    "t_site_label_multiplicities", "ring_sizes", "rings_by_size", "m2plus_metals", "mplus_metals",
}
BOOL_FIELDS = {"metal_O_clash", "metal_Si_clash", "geometry_warning"}
INT_FIELDS = {"formal_metal_charge", "n_framework_atoms", "n_atoms", "n_t_sites", "al1_index", "al2_index",
              "al_configuration_multiplicity", "al_graph_distance", "metal_index", "anchor_al_index",
              "seed_index", "seed_symmetry_degeneracy", "metal_O_coordination_number",
              "n_coordinating_oxygens_adjacent_to_Al", "nearest_ring_size", "structure_index"}
FLOAT_FIELDS = {"si_al_ratio", "al_al_distance_A", "min_metal_al_A", "max_metal_al_A",
                "min_metal_O_A", "min_metal_Si_A", "min_metal_T_A", "nearest_ring_center_distance_A",
                "min_cell_vector_A", "approx_min_metal_image_distance_A"}


def typed_row(row):
    result = {}
    for key, raw in row.items():
        if key is None or not key:
            continue
        if raw is None or raw == "":
            result[key] = None
        elif key in JSON_FIELDS:
            try:
                result[key] = json.loads(raw)
            except json.JSONDecodeError:
                result[key] = ast.literal_eval(raw)
        elif key in BOOL_FIELDS:
            result[key] = raw.strip().lower() in {"true", "1", "yes"}
        elif key in INT_FIELDS or key.startswith("n_") and raw.lstrip("-").isdigit():
            result[key] = int(raw)
        elif key in FLOAT_FIELDS or key.endswith("_A") or key.endswith("_A3"):
            val = float(raw)
            result[key] = val if math.isfinite(val) else None
        elif key in {"n_atoms_primitive", "n_T_sites", "n_Si", "n_O", "total_rings",
                      "single_al_multiplicity_sum", "valid_al_pair_multiplicity_sum",
                      "m2plus_raw_vector_seeds_per_metal", "m2plus_unique_vector_seeds_per_metal",
                      "mplus_raw_vector_seeds_per_metal", "mplus_unique_vector_seeds_per_metal",
                      "m2plus_total_structures", "mplus_total_structures"} and raw.lstrip("-").isdigit():
            result[key] = int(raw)
        else:
            result[key] = raw
    return result


def resolve_path(text, project_root, summary_dir):
    path = Path(text).expanduser()
    candidates = [path] if path.is_absolute() else [project_root / path, Path.cwd() / path, summary_dir / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Missing trajectory {text!r}; tried: {candidates}")


class TrajectoryCache:
    """Bounded cache: do not load an entire 100k-structure trajectory into memory."""
    def __init__(self, max_open=3):
        self.cache = OrderedDict()
        self.max_open = max_open

    def get(self, path, index):
        key = str(path)
        if key in self.cache:
            traj = self.cache.pop(key)
        else:
            traj = Trajectory(key, "r")
        self.cache[key] = traj
        if len(self.cache) > self.max_open:
            _, old = self.cache.popitem(last=False)
            old.close()
        if index < 0 or index >= len(traj):
            raise IndexError(f"{path}: index={index}, frames={len(traj)}")
        return traj[index]

    def close(self):
        for traj in self.cache.values():
            traj.close()
        self.cache.clear()


def rows_from_csv(path):
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("site_id"):
                yield typed_row(row)


def verify_sample(db, n):
    projection = {"_id": 1, "geometry": 1, "n_atoms": 1}
    cursor = db.db.structures.find({"structure_role": "initial"}, projection).limit(n)
    verified = 0
    for doc in cursor:
        atoms = unpack_atoms(doc["geometry"])
        if len(atoms) != doc["n_atoms"]:
            raise AssertionError(f"Atom count mismatch for {doc['_id']}")
        verified += 1
    print(f"Verified {verified} stored ASE structures (including SHA-256)")


def import_frameworks(db, path):
    if not path.is_file():
        LOG.warning("Framework summary not found: %s", path)
        return
    n = 0
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            document = typed_row(row)
            code = document.get("framework")
            if not code:
                continue
            document["updated_at"] = utcnow()
            db.db.frameworks.update_one({"_id": code}, {"$set": document,
                    "$setOnInsert": {"created_at": utcnow()}}, upsert=True)
            n += 1
    LOG.info("Imported %d framework summary documents", n)


def migrate(args):
    summary_dir = args.project_root / args.summary_dir
    csvs = [(kind, summary_dir / (kind + ".csv")) for kind in args.species]
    missing = [str(path) for _, path in csvs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing CSVs: {missing}")
    if args.dry_run:
        db = None
    else:
        db = DB(database=args.database)
        db.create_indexes()
        if not args.no_frameworks:
            import_frameworks(db, summary_dir / "framework_summary.csv")
    cache = TrajectoryCache(max_open=args.max_open)
    stats = Counter()
    try:
        for kind, csv_path in csvs:
            LOG.info("Processing %s", csv_path)
            batch = []

            def flush():
                if not batch:
                    return
                if args.dry_run:
                    for row in batch:
                        path = resolve_path(row["structure_file"], args.project_root, summary_dir)
                        atoms = cache.get(path, int(row["structure_index"]))
                        if atoms.info.get("site_id") not in (None, row["site_id"]):
                            raise ValueError(f"CSV / trajectory ID mismatch: {row['site_id']}")
                        if row.get("n_atoms") is not None and len(atoms) != row["n_atoms"]:
                            raise ValueError(f"Atom-count mismatch for {row['site_id']}")
                        # Exercise the serialization and checksum path in dry-run mode.
                        restored = unpack_atoms(pack_atoms(atoms))
                        if len(restored) != len(atoms):
                            raise AssertionError(f"Round-trip failed: {row['site_id']}")
                    stats["validated_without_db"] += len(batch)
                    batch.clear()
                    return
                ids = [row["site_id"] for row in batch]
                if not args.overwrite:
                    existing = {d["_id"] for d in db.db.structures.find({"_id": {"$in": ids}}, {"_id": 1})}
                else:
                    existing = set()
                operations = []
                for row in batch:
                    site_id = row["site_id"]
                    if site_id in existing:
                        stats["existing_skipped"] += 1
                        continue
                    path = resolve_path(row["structure_file"], args.project_root, summary_dir)
                    atoms = cache.get(path, int(row["structure_index"]))
                    traj_id = atoms.info.get("site_id")
                    if traj_id is not None and traj_id != site_id:
                        raise ValueError(f"CSV / trajectory site ID mismatch: {site_id} != {traj_id}")
                    if row.get("n_atoms") is not None and len(atoms) != row["n_atoms"]:
                        raise ValueError(f"Atom-count mismatch for {site_id}")
                    if row.get("metal_index") is not None and atoms[int(row["metal_index"])].symbol != row["metal"]:
                        raise ValueError(f"Wrong metal/index for {site_id}")
                    doc = {**row, "site_id": site_id, "structure_role": "initial",
                           "parent_structure_id": None, "geometry": pack_atoms(atoms),
                           "source": {"format": "ase-traj", "file": row["structure_file"],
                                      "index": row["structure_index"]},
                           "chemical_formula": atoms.get_chemical_formula(),
                           "updated_at": utcnow()}
                    if args.overwrite:
                        operation = UpdateOne({"_id": site_id}, {"$set": doc,
                            "$setOnInsert": {"created_at": utcnow()}}, upsert=True)
                    else:
                        operation = UpdateOne({"_id": site_id}, {"$setOnInsert": {
                            **doc, "created_at": utcnow()}}, upsert=True)
                    operations.append(operation)
                    stats["serialized"] += 1
                if operations:
                    result = db.db.structures.bulk_write(operations, ordered=False)
                    stats["inserted"] += result.upserted_count
                    stats["updated"] += result.modified_count
                batch.clear()

            for row in rows_from_csv(csv_path):
                if row.get("site_type") and row["site_type"] != kind:
                    raise ValueError(f"Site type mismatch in {csv_path}: {row['site_type']}")
                batch.append(row)
                stats["csv_rows"] += 1
                if len(batch) >= args.batch_size:
                    flush()
                if args.limit and stats["csv_rows"] >= args.limit:
                    break
                if stats["csv_rows"] % args.progress_every == 0:
                    LOG.info("Read %d rows | inserted=%d skipped=%d", stats["csv_rows"], stats["inserted"], stats["existing_skipped"])
            flush()
            if args.limit and stats["csv_rows"] >= args.limit:
                break
        LOG.info("Migration statistics: %s", dict(stats))
        if db and args.verify:
            verify_sample(db, args.verify)
    finally:
        cache.close()
        if db:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--summary-dir", type=Path, default=Path("data/structure_summaries"))
    parser.add_argument("--database", default="zeolite_dft")
    parser.add_argument("--species", nargs="+", choices=("mplus", "m2plus"), default=["m2plus", "mplus"])
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--max-open", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--verify", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true", help="Replace already-imported geometry and metadata")
    parser.add_argument("--dry-run", action="store_true", help="Validate CSV schema without MongoDB connection")
    parser.add_argument("--no-frameworks", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.project_root = args.project_root.resolve()
    if args.batch_size < 1 or args.progress_every < 1:
        parser.error("--batch-size and --progress-every must be positive")
    migrate(args)


if __name__ == "__main__":
    main()
