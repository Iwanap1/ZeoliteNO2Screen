"""Fast symmetry-aware vector seed enumeration for charge-balanced M2+-zeolites.

Designed to live at src/structures/m2plus_vector_generator.py and to reuse
ExtraFrameworkStructureGenerator (CIF loading, T/O connectivity, symmetry maps).
No ring enumeration, optimization, MACE or DFT is performed.

Reference: Wijerathne et al., JACS Au (2024), DOI 10.1021/jacsau.3c00632.
"""
from itertools import combinations

import pandas as pd
import yaml

from src.structures.efw_parent_class import ExtraFrameworkStructureGenerator


class M2PlusGenerator(ExtraFrameworkStructureGenerator):
    def __init__(self, config):
        super().__init__(config)
        self.settings = config["m2plus_vector"]
        self.max_al_distance = float(self.settings["max_al_distance_A"])
        self.position_tol = float(self.settings.get("position_tolerance_A", self.settings.get("cu_seed_symmetry_tolerance_A", 0.2)))
        self.cation = self.settings.get("metal", "Cu")
        self._pair_table = None

    @classmethod
    def from_yaml(cls, path="configs/m2plus_vector.yaml"):
        with open(path) as f:
            config = yaml.safe_load(f)
        return cls(config)

    def load_framework(self, code):
        atoms = super().load_framework(code)
        self._pair_table = None
        self.validate_t_coordination()
        return atoms

    def enumerate_pairs(self):
        """Classify all symmetry-unique Al pairs BEFORE distance filtering.

        Multiplicities refer to the full all-silica parent-cell symmetry orbit.
        """
        if self.framework is None:
            raise RuntimeError("Call load_framework(code) first")
        if self._pair_table is not None:
            return self._pair_table.copy()
        raw_pairs = list(combinations(self.t_indices, 2))
        unique = self.unique_pairs(raw_pairs)
        rows = []
        for k, entry in enumerate(unique):
            pair = tuple(map(int, entry["pair"]))
            d = float(self.framework.get_distance(*pair, mic=True))
            lowenstein = self.obeys_lowenstein(pair)
            within = d <= self.max_al_distance + 1e-8
            if not lowenstein and not within:
                status = "invalid_both"
            elif not lowenstein:
                status = "invalid_lowenstein"
            elif not within:
                status = "invalid_distance"
            else:
                status = "valid"
            rows.append({
                "pair_id": f"{self.framework_code}_{k:04d}",
                "framework": self.framework_code,
                "al_pair": pair,
                "al1": pair[0], "al2": pair[1],
                "multiplicity": int(entry["multiplicity"]),
                "al_distance_A": d,
                "lowenstein_valid": bool(lowenstein),
                "within_cutoff": bool(within),
                "status": status,
                "valid": status == "valid",
            })
        self._pair_table = pd.DataFrame(rows)
        assert int(self._pair_table.multiplicity.sum()) == len(raw_pairs), "Symmetry orbits do not cover all pairs"
        return self._pair_table.copy()

    def pair_center(self, pair):
        """Midpoint between nearest periodic images of the two Al/T sites."""
        i, j = map(int, pair)
        delta = self.framework.get_distance(i, j, mic=True, vector=True)
        return self.framework.positions[i] + 0.5 * delta

    def al_pair_structure(self, pair):
        atoms = self.substitute_al(tuple(map(int, pair)))
        atoms.info = {"framework": self.framework_code, "al_pair": tuple(map(int, pair))}
        return atoms

    def vector_seeds(self, pair):
        """Exactly 12 geometric metal proposals: six O-pairs around each Al."""
        return self.vector_metal_seeds(tuple(map(int, pair)))

    def _seed_equivalences(self, pair, seeds):
        return self.vector_seed_equivalences(tuple(map(int, pair)), seeds, self.position_tol)

    def make_structure(self, pair, seed, pair_id=None):
        pair = tuple(map(int, pair))
        atoms = self.make_vector_structure(pair, seed, self.cation, pair_id=pair_id)
        atoms.info["al_pair"] = pair
        return atoms

    def seed_table(self, pair, symmetry_reduce=True, pair_id=None):
        df, structures = self.vector_seed_table(
            tuple(map(int, pair)), self.cation, symmetry_reduce,
            self.position_tol, pair_id=pair_id,
        )
        for atoms in structures:
            atoms.info["al_pair"] = tuple(map(int, pair))
        return df, structures

    def count_structures(self, valid_only=True, per_pair=False):
        pairs = self.enumerate_pairs()
        if valid_only:
            pairs = pairs[pairs.valid]
        records = []
        for row in pairs.itertuples():
            seeds = self.vector_seeds(row.al_pair)
            groups = self._seed_equivalences(row.al_pair, seeds)
            records.append({
                "framework": row.framework, "pair_id": row.pair_id,
                "al_pair": row.al_pair, "al_distance_A": row.al_distance_A,
                "multiplicity": row.multiplicity, "status": row.status,
                "raw_seeds": len(seeds), "unique_seeds": len(groups),
            })
        df = pd.DataFrame(records, columns=["framework", "pair_id", "al_pair",
                "al_distance_A", "multiplicity", "status", "raw_seeds", "unique_seeds"])
        return df if per_pair else {
            "framework": self.framework_code,
            "T_sites": len(self.t_indices),
            "raw_al_pairs": len(self.t_indices) * (len(self.t_indices)-1) // 2,
            "symmetry_unique_al_pairs": len(self.enumerate_pairs()),
            "valid_al_pairs": int(self.enumerate_pairs().valid.sum()),
            "raw_vector_seeds": int(df.raw_seeds.sum()),
            "symmetry_unique_vector_seeds": int(df.unique_seeds.sum()),
        }
