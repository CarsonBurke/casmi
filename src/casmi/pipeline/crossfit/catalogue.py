"""The intact catalogue every judged list is read from, with per-row prior features computed the same way for every row.

Rows 0:N are the isomer store (`data/e2s/isomers`: PubChem, COCONUT, LOTUS; mass-sorted formula groups). Rows N:N+X
are the extension: structures of the curated catalogues (HMDB, ChEBI, LIPID MAPS, NPAtlas, COCONUT 2026, LOTUS) that
the store lacks, charged ones included, sorted by mass. Spectral-library sources (`massbank_2026`, `massspecgym_15`,
`train:*`) are not catalogues: a row that exists because the structure was measured is evidence for a judged
structure, so none is here. Nothing is ever deleted for a query.

`prior` (rows, len(PRIOR)) float16 holds database facts only (membership flags and annotation counts); no column
depends on the corpus, a split or a query.

    uv run python -m casmi.crossfit.catalogue      # writes OUT/catalogue/
"""

from __future__ import annotations

import json
from functools import cached_property

import numpy as np
import polars as pl

from casmi.crossfit import OUT, ROOT

STORE = ROOT / "data/e2s/isomers"
DB = ROOT / "data/db/structures.parquet"
CURATED = ROOT / "data/cache/curated_missing_structures_v2.parquet"
CURATED_PRIOR = ROOT / "data/cache/curated_prior_v2.parquet"
CATALOGUE_SOURCES = ("hmdb", "coconut_2026", "chebi", "lipidmaps_2026", "npatlas", "lotus")
DIR = OUT / "catalogue"

COUNTS = ("pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms", "coconut_organisms", "coconut_collections", "lotus_organisms")
FLAGS = ("in_pubchem", "in_coconut", "in_lotus")
CURATED_FLAGS = ("in_chebi", "in_hmdb", "in_lipidmaps", "in_npatlas")
PRIOR = (*[f"log1p_{c}" for c in COUNTS], *FLAGS, *CURATED_FLAGS, "np_likeness", "has_np_likeness", "atoms")


def _extension() -> pl.DataFrame:
    return (
        pl.read_parquet(CURATED)
        .filter(pl.col("primary_source").is_in(CATALOGUE_SOURCES) & pl.col("metric_key").is_not_null())
        .unique("metric_key", keep="first", maintain_order=True)
        .sort("charge_adj_mass", "metric_key")
    )


def build(workers: int = 4) -> dict:
    from numpy.lib.format import open_memmap

    from casmi.chem import formula_vector, morgan_fingerprints, parse_formula

    DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((STORE / "meta.json").read_text())
    n = meta["rows"]
    ext = _extension()
    x = ext.height
    prior = open_memmap(DIR / "prior.npy", mode="w+", dtype=np.float16, shape=(n + x, len(PRIOR)))
    db_row = np.load(STORE / "db_row.npy", mmap_mode="r")[:]
    col = {name: i for i, name in enumerate(PRIOR)}
    for c in COUNTS:
        v = pl.read_parquet(DB, columns=[c])[c].fill_null(0).cast(pl.Float32).to_numpy()
        prior[:n, col[f"log1p_{c}"]] = np.log1p(np.maximum(v[db_row], 0))
        del v
    flags = np.load(STORE / "flags.npy", mmap_mode="r")[:]
    for bit, name in enumerate(FLAGS):  # the store's bits: a representative carries its tautomers' sources too
        prior[:n, col[name]] = (flags >> bit) & 1
    npl = np.load(STORE / "np_likeness.npy", mmap_mode="r")[:]
    prior[:n, col["np_likeness"]] = np.nan_to_num(npl, nan=0.0)
    prior[:n, col["has_np_likeness"]] = np.isfinite(npl)
    prior[:n, col["atoms"]] = np.load(STORE / "atoms.npy", mmap_mode="r")[:] / 32.0
    # curated membership of store rows, by the database key
    cur = pl.read_parquet(CURATED_PRIOR, columns=["ik14", *CURATED_FLAGS]).group_by("ik14").agg(pl.col(CURATED_FLAGS).any())
    keys = np.asarray(cur["ik14"].to_numpy().astype("S14"))
    order = np.argsort(keys)
    keys = keys[order]
    ik14 = np.load(STORE / "ik14.npy", mmap_mode="r")
    for lo in range(0, n, 1 << 24):
        part = np.asarray(ik14[lo:lo + (1 << 24)])
        at = np.minimum(np.searchsorted(keys, part), len(keys) - 1)
        hit = keys[at] == part
        for name in CURATED_FLAGS:
            prior[lo:lo + len(part), col[name]] = hit & cur[name].to_numpy()[order][at]
    # the extension
    smiles = ext["smiles"].to_list()
    bits = morgan_fingerprints(smiles, workers)
    ok = bits.any(axis=1)
    formula = np.zeros((x, 16), np.int16)
    for i, f in enumerate(ext["formula"].to_list()):
        try:
            formula[i] = formula_vector(parse_formula(f.split("+")[0].split("-")[0]))
        except Exception:  # noqa: BLE001  an element outside the store's 16: the row keeps a zero formula
            ok[i] = False
    e = prior[n:]
    e[:] = 0
    for name in ("in_coconut", "in_lotus", *CURATED_FLAGS):
        e[:, col[name]] = ext[name].to_numpy()
    from rdkit import Chem

    e[:, col["atoms"]] = np.array([m.GetNumHeavyAtoms() if (m := Chem.MolFromSmiles(s)) else 0 for s in smiles]) / 32.0
    prior.flush()
    np.save(DIR / "ext_fp.npy", bits)
    np.save(DIR / "ext_formula.npy", formula)
    np.save(DIR / "ext_mass.npy", ext["charge_adj_mass"].to_numpy())
    np.save(DIR / "ext_ok.npy", ok)
    ext.select("metric_key", "ik14", "smiles", "formula", "charge", "primary_source").write_parquet(DIR / "ext.parquet")
    manifest = {"store_build": meta["build"], "store_rows": n, "extension_rows": x, "extension_unreadable": int((~ok).sum()),
                "prior": list(PRIOR), "sources": list(CATALOGUE_SOURCES)}
    (DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class Catalogue:
    """Memory-mapped arrays over rows 0:N+X. A mass window is two contiguous ranges (store rows, extension rows)."""

    def __init__(self):
        self.manifest = json.loads((DIR / "manifest.json").read_text())
        self.n, self.x = self.manifest["store_rows"], self.manifest["extension_rows"]
        store_meta = json.loads((STORE / "meta.json").read_text())
        assert store_meta["build"] == self.manifest["store_build"], "catalogue priors index another build of the store"
        self.fp = np.load(STORE / "fp.npy", mmap_mode="r")
        self.ident = np.load(STORE / "ident.npy", mmap_mode="r")
        self.group_off = np.load(STORE / "group_off.npy")
        self.group_mass = np.load(STORE / "group_mass.npy")
        self.group_formula = np.load(STORE / "group_formula.npy")
        self.prior = np.load(DIR / "prior.npy", mmap_mode="r")
        self.ext_fp = np.load(DIR / "ext_fp.npy")
        self.ext_formula = np.load(DIR / "ext_formula.npy")
        self.ext_mass = np.load(DIR / "ext_mass.npy")
        self.ext_ok = np.load(DIR / "ext_ok.npy")

    @cached_property
    def ext(self) -> pl.DataFrame:
        return pl.read_parquet(DIR / "ext.parquet")

    def window(self, mass: np.ndarray, ppm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per query mass: store rows lo:hi and extension rows lo:hi (extension rows are N + index) within `ppm`."""
        mass = np.asarray(mass, np.float64)
        lo, hi = mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)
        g_lo, g_hi = np.searchsorted(self.group_mass, lo, "left"), np.searchsorted(self.group_mass, hi, "right")
        return (self.group_off[g_lo], self.group_off[g_hi],
                np.searchsorted(self.ext_mass, lo, "left"), np.searchsorted(self.ext_mass, hi, "right"))

    def ext_row_of(self, metric_keys: list[str]) -> np.ndarray:
        """Extension index of each metric key, -1 if none."""
        index = {k: i for i, k in enumerate(self.ext["metric_key"].to_list())}
        return np.array([index.get(k, -1) for k in metric_keys], np.int64)


if __name__ == "__main__":
    import os

    print(json.dumps(build(int(os.environ.get("CASMI_THREADS", "4"))), indent=2))
