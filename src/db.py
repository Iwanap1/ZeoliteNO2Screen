"""MongoDB access and lossless ASE geometry storage for zeolite_dft.

Requires: pip install pymongo python-dotenv ase numpy
"""
from __future__ import annotations

import hashlib
import os
import zlib
from datetime import datetime, timezone

import numpy as np
from bson.binary import Binary
from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient
from pymongo.errors import ConfigurationError
from ase.io.jsonio import encode, decode


def utcnow():
    return datetime.now(timezone.utc)


def pack_atoms(atoms):
    """Store all ASE-supported Atoms data (cell, PBC, arrays, constraints, info)."""
    data = encode(atoms).encode("utf-8")
    return {
        "format": "ase-json-zlib-v1",
        "data": Binary(zlib.compress(data, level=6)),
        "sha256": hashlib.sha256(data).hexdigest(),
        "uncompressed_bytes": len(data),
    }


def unpack_atoms(payload, verify=True):
    if payload["format"] != "ase-json-zlib-v1":
        raise ValueError(f"Unknown geometry format: {payload['format']}")
    data = zlib.decompress(bytes(payload["data"]))
    if verify and hashlib.sha256(data).hexdigest() != payload["sha256"]:
        raise ValueError("ASE geometry checksum mismatch")
    atoms = decode(data.decode("utf-8"))
    if not hasattr(atoms, "positions") or not hasattr(atoms, "cell"):
        raise TypeError("Deserialized object is not ASE Atoms")
    return atoms


def pack_embedding(array):
    arr = np.asarray(array, dtype="<f4", order="C")
    return {"format": "float32-zlib-v1", "shape": list(arr.shape),
            "data": Binary(zlib.compress(arr.tobytes(), level=3))}


def unpack_embedding(payload):
    if payload["format"] != "float32-zlib-v1":
        raise ValueError(f"Unknown embedding format: {payload['format']}")
    shape = tuple(payload["shape"])
    raw = zlib.decompress(bytes(payload["data"]))
    if len(raw) != int(np.prod(shape)) * 4:
        raise ValueError("Embedding byte length mismatch")
    return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()


class DB:
    def __init__(self, uri=None, database="zeolite_dft", timeout_ms=15000):
        load_dotenv()
        uri = uri or os.getenv("MONGO")
        if not uri:
            raise ConfigurationError("Set MONGO in .env or pass uri=... to DB")
        self.client = MongoClient(uri, serverSelectionTimeoutMS=timeout_ms)
        self.client.admin.command("ping")
        self.db = self.client[database]

    def create_indexes(self):
        sites = self.db.structures
        sites.create_index([("framework", ASCENDING), ("metal", ASCENDING), ("site_type", ASCENDING)])
        sites.create_index([("al_configuration_id", ASCENDING), ("metal", ASCENDING)])
        sites.create_index([("structure_role", ASCENDING), ("parent_structure_id", ASCENDING)])
        sites.create_index([("geometry_warning", ASCENDING)])
        sites.create_index([("al_al_distance_A", ASCENDING)])
        self.db.embeddings.create_index([("structure_id", ASCENDING), ("model_id", ASCENDING), ("embedding_type", ASCENDING)], unique=True)
        jobs = self.db.calculations
        jobs.create_index([("structure_id", ASCENDING), ("status", ASCENDING)])
        jobs.create_index([("calculation_type", ASCENDING), ("adsorbate", ASCENDING)])
        jobs.create_index([("status", ASCENDING), ("updated_at", ASCENDING)])

    def get_atoms(self, site_id, verify=True):
        doc = self.db.structures.find_one({"_id": site_id}, {"geometry": 1, "site_id": 1})
        if doc is None:
            raise KeyError(site_id)
        atoms = unpack_atoms(doc["geometry"], verify=verify)
        atoms.info.setdefault("site_id", site_id)
        return atoms

    def put_atoms(self, site_id, atoms, *, role="relaxed", parent_structure_id=None, metadata=None):
        """Add an independent structure, e.g. a DFT-relaxed clean/adsorbed geometry."""
        if role == "initial" and parent_structure_id:
            raise ValueError("Initial structures should not have a parent structure")
        doc = {
            "site_id": site_id, "structure_role": role,
            "parent_structure_id": parent_structure_id,
            "n_atoms": len(atoms), "chemical_formula": atoms.get_chemical_formula(),
            "geometry": pack_atoms(atoms), "updated_at": utcnow(),
            **(metadata or {}),
        }
        self.db.structures.update_one({"_id": site_id}, {"$set": doc,
            "$setOnInsert": {"created_at": utcnow()}}, upsert=True)

    def put_embedding(self, structure_id, model_id, array, *, embedding_type="metal_center", metadata=None):
        """Store one model-versioned embedding independently from structural metadata."""
        key = {"structure_id": structure_id, "model_id": model_id, "embedding_type": embedding_type}
        self.db.embeddings.update_one(key, {"$set": {
            "embedding": pack_embedding(array), "metadata": metadata or {}, "updated_at": utcnow(),
        }, "$setOnInsert": {"created_at": utcnow()}}, upsert=True)

    def get_embedding(self, structure_id, model_id, *, embedding_type="metal_center"):
        doc = self.db.embeddings.find_one({"structure_id": structure_id, "model_id": model_id,
                                           "embedding_type": embedding_type}, {"embedding": 1})
        if doc is None:
            raise KeyError((structure_id, model_id, embedding_type))
        return unpack_embedding(doc["embedding"])

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
