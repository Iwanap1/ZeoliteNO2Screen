"""Fast single-Al M+ vector seed enumeration; no ZSE rings or optimisation."""
from pathlib import Path

import pandas as pd
import yaml

from src.structures.efw_parent_class import ExtraFrameworkStructureGenerator


class MPlusGenerator(ExtraFrameworkStructureGenerator):
    """One charge-compensating framework Al per M+ cation.

    Six initial metal positions per unique Al site, symmetry-reduced using
    the symmetry of that Al-substituted framework. These are starting seeds,
    not validated energy minima or experimentally populated sites.
    """

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.settings = config.get("mplus_vector", {})
        self.position_tol = float(self.settings.get(
            "position_tolerance_A", self.settings.get("cu_seed_symmetry_tolerance_A", 0.2)
        ))
        self.cation = self.settings.get("metal", config.get("species", {}).get("M+", {}).get("metals", ["Cu"])[0])
        self._al_table = None

    @classmethod
    def from_yaml(cls, path="configs/mplus_vector.yaml"):
        with open(path) as f:
            return cls(yaml.safe_load(f))

    def load_framework(self, code: str):
        atoms = super().load_framework(code)
        self._al_table = None
        self.validate_t_coordination()
        return atoms

    def enumerate_al_sites(self) -> pd.DataFrame:
        """Unique substitution sites; multiplicity sums to number of T sites."""
        if self.framework is None:
            raise RuntimeError("Call load_framework(code) first")
        if self._al_table is None:
            self._al_table = pd.DataFrame([
                {
                    "site_id": f"{self.framework_code}_{i:04d}",
                    "framework": self.framework_code,
                    "al_index": entry["al_index"],
                    "multiplicity": entry["multiplicity"],
                    "valid": True,
                }
                for i, entry in enumerate(self.unique_single_al_sites())
            ], columns=["site_id", "framework", "al_index", "multiplicity", "valid"])
        return self._al_table.copy()

    def candidate_al_sites(self) -> list[dict]:
        """Compatibility with previous M+ generator calls."""
        return self.enumerate_al_sites().to_dict("records")

    def al_site_structure(self, al_index: int):
        atoms = self.substitute_al((int(al_index),))
        atoms.info = {"framework": self.framework_code, "al_index": int(al_index)}
        return atoms

    def vector_seeds(self, al_index: int) -> list[dict]:
        return self.vector_metal_seeds((int(al_index),))

    def _seed_equivalences(self, al_index: int, seeds: list[dict]) -> list[dict]:
        return self.vector_seed_equivalences((int(al_index),), seeds, self.position_tol)

    def make_structure(self, al_index: int, seed: dict, site_id: str = None):
        atoms = self.make_vector_structure((int(al_index),), seed, self.cation, site_id=site_id)
        atoms.info["al_index"] = int(al_index)
        return atoms

    def seed_table(self, al_index: int, symmetry_reduce: bool = True,
                   site_id: str = None, metal: str = None):
        """Return metadata DataFrame and ASE candidate structures for one Al site."""
        metal = metal or self.cation
        df, structures = self.vector_seed_table(
            (int(al_index),), metal, symmetry_reduce, self.position_tol, site_id=site_id,
        )
        for atoms in structures:
            atoms.info["al_index"] = int(al_index)
        return df, structures

    def count_structures(self, per_site: bool = False):
        records = []
        for row in self.enumerate_al_sites().itertuples():
            seeds = self.vector_seeds(row.al_index)
            groups = self._seed_equivalences(row.al_index, seeds)
            records.append({
                "framework": row.framework, "site_id": row.site_id,
                "al_index": row.al_index, "multiplicity": row.multiplicity,
                "raw_seeds": len(seeds), "unique_seeds": len(groups),
            })
        df = pd.DataFrame(records, columns=[
            "framework", "site_id", "al_index", "multiplicity", "raw_seeds", "unique_seeds"
        ])
        return df if per_site else {
            "framework": self.framework_code,
            "T_sites": len(self.t_indices),
            "raw_al_sites": len(self.t_indices),
            "symmetry_unique_al_sites": len(df),
            "raw_vector_seeds": int(df.raw_seeds.sum()),
            "symmetry_unique_vector_seeds": int(df.unique_seeds.sum()),
        }

    def generate(self) -> list:
        """Generate across configured frameworks and M+ metals.

        `mplus_vector.metal` selects the default metal when requesting one
        framework manually; `species.M+.metals` controls a batch generation.
        """
        structures = []
        species = self.config.get("species", {}).get("M+", {})
        if not species.get("enabled", True):
            return structures
        metals = species.get("metals", [self.cation])
        for code in self.config["frameworks"]["codes"]:
            self.load_framework(code)
            sites = self.enumerate_al_sites()
            for metal in metals:
                for row in sites.itertuples():
                    _, seeds = self.seed_table(row.al_index, site_id=row.site_id, metal=metal)
                    structures.extend(seeds)
        return structures
