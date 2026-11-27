"""Read frozen measured neighbors and drawn two-cut fragments under the V4 holdout."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.analog_ctx.alignment import FragmentIndex
from casmi.forward.refit import require_reference_prefix, signed
from casmi.molstore import MolStore
from casmi.omni.startup import file_identity
from casmi.structure.graph import clipped
from scripts.subspec.graphs import GraphBook
from scripts.subspec.library import GUARD, library

EVAL = Path("tmp/analog_ctx_20261124/eval")
V4_CORPUS = Path("tmp/omni_np_v4_20261125/corpus")
PACK = Path("e2s/kgroups/packed")
RECEIPTS = {
    "np500": "315040ce132f7299a4c65956fff05b9bf5da19a70b3f98f82632469831d260cd",
    "np500-perm": "9bee7f6469118868062aa67ab0ff91b8db56f4a1add09402f3f9a24a3339bbf3",
    "w1": "d48c146fbe3fcf7bc337e9ac1972eff72dec6aced6eea69d7dbcb273360a7315",
    "h1": "c4d191bfb375227e86e05e025b57b5e6e349453e56c229ca144870f5e492b34d",
}
ARCHIVE = {
    "np500-table": "np500",
    "np500-table_perm": "np500-perm",
    "np500-perm": "np500-perm",
    "np500-k64": "np500",
    "h1-k128": "h1",
    "w1-disjoint": "w1",
    "w1-disjoint-1713": "w1",
    "w1-disjoint_1713": "w1",
}


@dataclass(frozen=True, slots=True)
class Donor:
    query_row: int
    scan: int
    mol_id: int
    key: str
    smiles: str
    formula: str
    packed_row: int
    similarity: float


def two_cut_index(store: MolStore, row: int) -> FragmentIndex:
    """Index the native ≤2-cut subset while retaining molecule-local mask atom order."""
    vectors, mass = store.formula_table(row)
    low, high, cuts, _, formulas = store.fragments(row)
    keep = (cuts <= 2)
    low, high, formulas = low[keep], high[keep], formulas[keep]
    used, local = np.unique(formulas, return_inverse=True)
    masses = mass[used]
    order = np.argsort(masses, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(local, minlength=len(used)))]
    return FragmentIndex(vectors[used], masses, order, masses[order], offsets,
                         np.argsort(local, kind="stable"), low, high)


class DonorBank:
    def __init__(self, data: Path, held_keys: set[str]):
        self.data = data
        self.held_keys = held_keys
        self.store, allowed, owners, self.audit, self.inputs = library(data, held_keys)
        self.audit["neighbors"] = {}
        self._allowed = np.zeros(len(self.store), dtype=bool)
        self._allowed[allowed] = True

        # The V4 copy proof maps the registered serving-library prefix to the fit corpus by stable IDs.
        # Keep the V4 raw peaks, rather than trusting an older archive's copy of the serving arrays.
        guard = json.loads((data / GUARD).read_text())
        corpus_meta = self.store.path / "meta.parquet"
        serving = signed(data / "library/spectra_store/meta.parquet", guard["outer_mirrors"]["serving_meta"])
        physical = ["spec_id", "mol_id"]
        require_reference_prefix(pl.read_parquet(corpus_meta, columns=physical),
                                 pl.read_parquet(serving, columns=physical))
        self.inputs.append(serving)

        corpus = json.loads((data / V4_CORPUS / "manifest.json").read_text())
        members = signed(data / V4_CORPUS / "members.parquet", corpus["outputs"]["members.parquet"])
        packed_rows = pl.read_parquet(members, columns=["mol_id", "row"]).cast({"mol_id": pl.Int64})
        self.owners = (owners.join(packed_rows.rename({"row": "packed_row"}), on="mol_id", validate="1:1")
                       .rename({"key": "metric_key"}))

        pack = data / PACK
        stamp = corpus["layout"]
        if (Path(stamp["pack"]).resolve() != pack.resolve()
                or any(file_identity(pack / name) != expected
                       for name, expected in stamp["packed_files"].items())):
            raise ValueError("two-cut donor masks do not address the signed V4 packed drawing")
        self.packed = MolStore(pack)
        self.inputs.append(pack / "packed.json")
        self._fragment = lru_cache(maxsize=2048)(self._index)

    def neighbors(self, name: str, queries: pl.DataFrame) -> dict[int, list[Donor]]:
        archive = ARCHIVE.get(name, name)
        root = self.data / EVAL / archive
        manifest = root / "eval-pack.json"
        if receipt.file_digest(manifest)["sha256"] != RECEIPTS[archive]:
            raise ValueError(f"the registered physical donor archive changed: {name}")
        seal = json.loads(manifest.read_text())
        if seal["panel"] != archive:
            raise ValueError(f"the donor archive addresses a different query lane: {name}")
        path = signed(root / "donors.parquet", seal["donors"])
        self.inputs.extend([manifest, path])
        binding = queries.select("qid", "spectra").explode("spectra").drop_nulls().cast({
            "qid": pl.UInt32, "spectra": pl.Int64}).rename({"spectra": "query_row"}).unique()
        rows = pl.read_parquet(path).cast({"qid": pl.UInt32, "query_row": pl.Int64, "mol_id": pl.Int64})
        rows = rows.join(queries.select(pl.col("qid").cast(pl.UInt32)), on="qid", how="semi")
        paired = rows.join(binding, on=["qid", "query_row"], how="semi")
        physical_rows = paired["lib_row"].to_numpy()
        inside = (physical_rows >= 0) & (physical_rows < len(self.store))
        admitted = inside.copy()
        admitted[inside] &= self._allowed[physical_rows[inside]]
        kept = paired.filter(pl.Series(admitted))
        if not np.array_equal(self.store.mol_id[kept["lib_row"].to_numpy()], kept["mol_id"].to_numpy()):
            raise ValueError(f"a physical donor and recorded owner disagree: {name}")
        joined = kept.join(self.owners.select("mol_id", "metric_key", "smiles", "formula", "packed_row"),
                           on=["mol_id", "metric_key"], validate="m:1", how="left")
        if joined["packed_row"].null_count() or any(key in self.held_keys for key in joined["metric_key"]):
            raise ValueError(f"a retained donor key differs from the exact V4 drawing: {name}")
        if len(paired) and not len(joined):
            raise ValueError(f"no prior neighbors survive the exact V4 donor admission: {name}")
        self.audit["neighbors"][name] = {
            "queries": len(queries), "archived_rows": len(rows), "acquisition_bound_rows": len(paired),
            "admitted_rows": len(joined), "admitted_queries": joined["qid"].n_unique(),
        }
        result: dict[int, list[Donor]] = {}
        for qid, qr, ref, mid, key, smiles, formula, packed, sim in joined.sort(
            ["qid", "sim", "lib_row"], descending=[False, True, False]
        ).select("qid", "query_row", "lib_row", "mol_id", "metric_key", "smiles", "formula", "packed_row", "sim").iter_rows():
            result.setdefault(qid, []).append(Donor(qr, ref, mid, key, smiles, formula, packed, sim))
        return result

    def drawn_order(self, donor: Donor, graph: GraphBook) -> bool:
        """Verify that cached exact drawing atom IDs name the same vertices as mask bits."""
        cached = graph.rows.get(donor.smiles)
        if cached is None or cached[0] != 0:
            return False
        columns = graph.columns[cached[0]]
        start, stop = columns["atom_off"][cached[1]:cached[1] + 2]
        b0, b1 = columns["bond_off"][cached[1]:cached[1] + 2]
        bonds, bond_feat = self.packed.bond_arrays(donor.packed_row)
        return (np.array_equal(self.packed.atoms(donor.packed_row), clipped(columns["atom"][start:stop]))
                and np.array_equal(bonds, columns["bond"][b0:b1])
                and np.array_equal(bond_feat, columns["bond_feat"][b0:b1]))

    def _index(self, packed_row: int) -> FragmentIndex:
        return two_cut_index(self.packed, packed_row)

    def fragment(self, donor: Donor) -> FragmentIndex:
        return self._fragment(donor.packed_row)
