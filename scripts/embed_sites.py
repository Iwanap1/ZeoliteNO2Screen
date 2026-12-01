"""Embed unrelaxed M+/M2+ zeolite sites already stored in MongoDB.

Run from project root: python scripts/embed_sites.py --method geometric --limit 100
Requires scripts/zeolite_db.py from the previous migration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from pymongo import UpdateOne
from pymongo.errors import AutoReconnect, ConnectionFailure, NetworkTimeout, OperationFailure
from src.db import DB, pack_embedding, unpack_atoms

LOG = logging.getLogger("embed_sites")
GEOM_VERSION = "metal-local-geometry-v1"
O_K = 8
SI_K = 6
AL_K = 2
RADII = (2.5, 3.0, 4.0, 5.0, 6.0)


def utcnow():
    return datetime.now(timezone.utc)


def metal_index(atoms, metal):
    ids = [a.index for a in atoms if a.symbol == metal]
    if len(ids) != 1:
        raise ValueError(f"Expected one {metal} atom; found {len(ids)}")
    return ids[0]


def distances(atoms, source, indices):
    if len(indices) == 0:
        return np.empty(0, dtype=float)
    return np.asarray(atoms.get_distances(source, indices, mic=True), dtype=float)


def padded_sorted(values, count, default=20.0):
    vals = sorted(float(x) for x in values)
    return [*vals[:count], *([default] * max(0, count - len(vals)))]


def angles_near_metal(atoms, index, ids, count=4):
    if len(ids) < 2:
        return [0.0] * (count * (count - 1) // 2)
    dis = distances(atoms, index, ids)
    close_ids = [ids[i] for i in np.argsort(dis)[:count]]
    vectors = np.array([atoms.get_distance(index, j, mic=True, vector=True) for j in close_ids])
    norms = np.linalg.norm(vectors, axis=1)
    values = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            cosine = float(np.dot(vectors[i], vectors[j]) / max(norms[i] * norms[j], 1e-12))
            values.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    return padded_sorted(values, count * (count - 1) // 2, default=0.0)


def geometric_features(atoms, metal, charge, al_cutoff=6.0):
    """Fixed-length, rotation/translation-invariant local geometry for a single cation.

    Distances use minimum-image convention; no fitted/scaled values or DFT targets.
    Missing neighbour distances are padded with 20 Å, with explicit counts supplied.
    """
    m = metal_index(atoms, metal)
    by_symbol = {s: [a.index for a in atoms if a.symbol == s and a.index != m]
                 for s in ("O", "Si", "Al")}
    d = {s: distances(atoms, m, ids) for s, ids in by_symbol.items()}
    names, values = [], []

    def add(name, value):
        names.append(name)
        values.append(float(value))

    add("metal_atomic_number", atoms[m].number)
    add("metal_formal_charge", charge)
    add("n_framework_Si", len(by_symbol["Si"]))
    add("n_framework_Al", len(by_symbol["Al"]))
    add("n_framework_O", len(by_symbol["O"]))
    add("Si_Al_ratio", len(by_symbol["Si"]) / max(len(by_symbol["Al"]), 1))
    add("cell_volume_A3", atoms.cell.volume)
    add("volume_per_T_A3", atoms.cell.volume / max(len(by_symbol["Si"]) + len(by_symbol["Al"]), 1))

    for sym, n in (("O", O_K), ("Si", SI_K), ("Al", AL_K)):
        for i, dist in enumerate(padded_sorted(d[sym], n), start=1):
            add(f"M_{sym}_d{i:02d}_A", dist)
        for radius in RADII:
            add(f"M_{sym}_n_within_{radius:g}A", int(np.count_nonzero(d[sym] < radius)))

    for i, angle in enumerate(angles_near_metal(atoms, m, by_symbol["O"]), start=1):
        add(f"nearest4_O_M_O_angle_sorted_{i:02d}_deg", angle)

    # Local oxygen angular-spread tensor (truncated at cutoff); zero if none.
    close_o = [int(by_symbol["O"][i]) for i in np.where(d["O"] <= al_cutoff)[0]]
    vectors = np.array([atoms.get_distance(m, o, mic=True, vector=True) for o in close_o])
    if len(vectors):
        unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        eigs = np.linalg.eigvalsh((unit.T @ unit) / len(unit))
        eigs = np.sort(eigs)[::-1]
    else:
        eigs = np.zeros(3)
    for i, v in enumerate(eigs, start=1):
        add(f"O_direction_tensor_eigenvalue_{i}", v)

    al_ids = by_symbol["Al"]
    if len(al_ids) == 2:
        add("Al_Al_distance_A", atoms.get_distance(al_ids[0], al_ids[1], mic=True))
        v1 = atoms.get_distance(m, al_ids[0], mic=True, vector=True)
        v2 = atoms.get_distance(m, al_ids[1], mic=True, vector=True)
        add("Al_M_Al_angle_deg", np.degrees(np.arccos(np.clip(
            np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-12), -1, 1))))
        add("M_Al_distance_asymmetry_A", abs(np.linalg.norm(v1) - np.linalg.norm(v2)))
    else:
        add("Al_Al_distance_A", 0)
        add("Al_M_Al_angle_deg", 0)
        add("M_Al_distance_asymmetry_A", 0)

    # Framework connectivity near the cation: oxygen nearest to Al versus Si.
    close_o_dist = d["O"]
    for radius in (2.7, 3.5, 4.5):
        n_AlO = 0
        for oi, md in zip(by_symbol["O"], close_o_dist):
            if md < radius and len(al_ids):
                if np.min(atoms.get_distances(oi, al_ids, mic=True)) < 2.1:
                    n_AlO += 1
        add(f"Al_adjacent_O_within_{radius:g}A", n_AlO)

    arr = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite geometric descriptor")
    return arr, names


def mace_calculator(model_name, device, dtype):
    from mace.calculators import MACECalculator, mace_mp
    # Also support a user-supplied *.model checkpoint.
    if Path(model_name).is_file():
        return MACECalculator(model_paths=str(Path(model_name).resolve()), device=device, default_dtype=dtype)
    return mace_mp(model=model_name, device=device, default_dtype=dtype)


def mace_features(atoms, calc, metal, oxygen_radius=4.0, num_layers=-1):
    m = metal_index(atoms, metal)
    desc = calc.get_descriptors(atoms, invariants_only=True, num_layers=num_layers)
    if isinstance(desc, list):
        if len(desc) != 1:
            raise ValueError("Expected a single MACE model; ensemble descriptors not supported")
        desc = desc[0]
    desc = np.asarray(desc, dtype=np.float32)
    if desc.ndim != 2 or desc.shape[0] != len(atoms):
        raise ValueError(f"Unexpected MACE descriptor shape {desc.shape}, expected ({len(atoms)}, features)")
    o_ids = [a.index for a in atoms if a.symbol == "O"]
    local = [o_ids[i] for i, dist in enumerate(distances(atoms, m, o_ids)) if dist <= oxygen_radius]
    shell = desc[local].mean(axis=0) if local else np.zeros(desc.shape[1], np.float32)
    return desc[m].copy(), np.asarray(shell, np.float32), len(local)


def make_embedding_doc(site, method, model_id, embedding_type, array, extra):
    record_id = f"{site['_id']}|{model_id}|{embedding_type}"
    return {
        "_id": record_id, "structure_id": site["_id"], "model_id": model_id,
        "embedding_type": embedding_type, "method": method,
        "embedding": pack_embedding(array), "metadata": extra,
        "created_at": utcnow(), "updated_at": utcnow(),
    }


def batch_chunks(iterable, n):
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) >= n:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def push_ops(coll, ops, retries=5):
    if not ops:
        return
    for attempt in range(retries):
        try:
            coll.bulk_write(ops, ordered=False)
            return
        except (AutoReconnect, ConnectionFailure, NetworkTimeout) as exc:
            if attempt == retries - 1:
                raise
            delay = min(2 ** attempt, 30)
            LOG.warning("Transient MongoDB write error: %s; retrying in %s s", exc, delay)
            time.sleep(delay)


def migrate(args):
    methods = ("geometric", "mace") if args.method == "both" else (args.method,)
    geom_id = GEOM_VERSION
    model_id = f"mace-mp-{args.model}-invariants-layers{args.num_layers}-dtype{args.dtype}-O{args.oxygen_radius:g}A"
    if Path(args.model).is_file():
        digest = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()[:16]
        model_id = f"mace-checkpoint-sha256-{digest}-invariants-layers{args.num_layers}-O{args.oxygen_radius:g}A"
    mace_types = ("metal_center", "oxygen_shell_mean")
    types = {"geometric": ("metal_local_geometry",), "mace": mace_types}
    feature_manifest = Path(args.manifest)
    feature_manifest.parent.mkdir(parents=True, exist_ok=True)
    error_file = Path(args.error_log)
    error_file.parent.mkdir(parents=True, exist_ok=True)

    calc = None
    if "mace" in methods and not args.dry_run:
        calc = mace_calculator(args.model, args.device, args.dtype)

    with DB() as db:
        coll = db.db.embeddings
        # One small set of writes per source chunk; skip completed IDs without recomputation.
        query = {"structure_role": "initial", "site_type": {"$in": ["mplus", "m2plus"]}}
        if args.frameworks:
            query["framework"] = {"$in": args.frameworks}
        if args.metals:
            query["metal"] = {"$in": args.metals}
        if args.site_type != "both":
            query["site_type"] = args.site_type

        count = 0
        succeeded, skipped, failed = 0, 0, 0
        cursor = db.db.structures.find(query, {"geometry": 1, "framework": 1, "site_type": 1,
                                             "metal": 1, "formal_metal_charge": 1, "structure_role": 1},
                                      no_cursor_timeout=True, batch_size=args.read_batch)
        try:
            for chunk in batch_chunks(cursor, args.read_batch):
                if args.limit is not None:
                    chunk = chunk[:max(0, args.limit - count)]
                if not chunk:
                    break
                candidate_ids = [f"{site['_id']}|{geom_id}|metal_local_geometry" for site in chunk] if "geometric" in methods else []
                if "mace" in methods:
                    candidate_ids += [f"{site['_id']}|{model_id}|{typ}" for site in chunk for typ in mace_types]
                existing = set() if args.overwrite else {
                    doc["_id"] for doc in coll.find({"_id": {"$in": candidate_ids}}, {"_id": 1})
                }
                ops = []
                for site in chunk:
                    count += 1
                    needed = [(meth, geom_id if meth == "geometric" else model_id, typ)
                              for meth in methods for typ in types[meth]
                              if args.overwrite or f"{site['_id']}|{geom_id if meth == 'geometric' else model_id}|{typ}" not in existing]
                    if not needed:
                        skipped += 1
                        continue
                    if args.dry_run:
                        succeeded += 1
                        continue
                    try:
                        atoms = unpack_atoms(site["geometry"])
                        metal = site.get("metal")
                        if not metal:
                            raise ValueError("Missing metal in structure document")
                        charge = site.get("formal_metal_charge")
                        if charge is None:
                            charge = 2 if site.get("site_type") == "m2plus" else 1
                        if any(x[0] == "geometric" for x in needed):
                            vector, names = geometric_features(atoms, metal, charge)
                            doc = make_embedding_doc(site, "geometric", geom_id, "metal_local_geometry", vector, {
                                "feature_names": names, "schema_version": GEOM_VERSION,
                                "dimensions": len(vector), "unrelaxed": True,
                            })
                            ops.append(UpdateOne({"_id": doc["_id"]}, {"$set": {k: v for k, v in doc.items() if k not in ("_id", "created_at")}, "$setOnInsert": {"created_at": doc["created_at"]}}, upsert=True))
                        if any(x[0] == "mace" for x in needed):
                            center, o_mean, n_o = mace_features(atoms, calc, metal, args.oxygen_radius, args.num_layers)
                            for typ, vector in (("metal_center", center), ("oxygen_shell_mean", o_mean)):
                                if ("mace", model_id, typ) not in needed:
                                    continue
                                doc = make_embedding_doc(site, "mace", model_id, typ, vector, {
                                    "mace_model": args.model, "device_at_extraction": args.device,
                                    "dtype": args.dtype, "num_layers": args.num_layers,
                                    "invariants_only": True, "oxygen_shell_radius_A": args.oxygen_radius,
                                    "oxygen_atoms_pooled": n_o, "unrelaxed": True,
                                })
                                ops.append(UpdateOne({"_id": doc["_id"]}, {"$set": {k: v for k, v in doc.items() if k not in ("_id", "created_at")}, "$setOnInsert": {"created_at": doc["created_at"]}}, upsert=True))
                        succeeded += 1
                    except Exception as exc:
                        failed += 1
                        with error_file.open("a") as f:
                            f.write(json.dumps({"site_id": site["_id"], "error": repr(exc), "time": utcnow().isoformat()}) + "\n")
                        LOG.error("Failed %s: %s", site["_id"], exc)
                        if failed >= args.max_errors:
                            if ops:
                                push_ops(coll, ops)
                            raise RuntimeError("Too many embedding failures; see error log") from exc
                if ops:
                    # Small idempotent upsert batches, also safe after ambiguous network failures.
                    push_ops(coll, ops)
                LOG.info("Processed %d sites | computed %d | already complete %d | errors %d", count, succeeded, skipped, failed)
                if args.limit is not None and count >= args.limit:
                    break
        finally:
            cursor.close()
        manifest = {"geometric_model_id": geom_id if "geometric" in methods else None,
                    "mace_model_id": model_id if "mace" in methods else None,
                    "method": args.method, "mace_model": args.model if "mace" in methods else None,
                    "num_layers": args.num_layers if "mace" in methods else None,
                    "oxygen_shell_radius_A": args.oxygen_radius if "mace" in methods else None,
                    "sites_processed": count, "sites_computed": succeeded,
                    "sites_skipped": skipped, "sites_failed": failed,
                    "run_time_utc": utcnow().isoformat()}
        feature_manifest.write_text(json.dumps(manifest, indent=2))
        LOG.info("Finished. %s", manifest)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["geometric", "mace", "both"], default="geometric")
    p.add_argument("--model", default="medium", help="MACE-MP alias (e.g. medium), or local *.model checkpoint")
    p.add_argument("--device", default="cpu", help="cpu, cuda, or mps")
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--num-layers", type=int, default=-1)
    p.add_argument("--oxygen-radius", type=float, default=4.0)
    p.add_argument("--frameworks", nargs="*", default=[])
    p.add_argument("--metals", nargs="*", default=[])
    p.add_argument("--site-type", choices=["mplus", "m2plus", "both"], default="both")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--read-batch", type=int, default=20, help="Small batches suitable for Cosmos DB")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-errors", type=int, default=30)
    p.add_argument("--error-log", default="data/embedding_logs/errors.jsonl")
    p.add_argument("--manifest", default="data/embedding_logs/last_run.json")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    migrate(args)
