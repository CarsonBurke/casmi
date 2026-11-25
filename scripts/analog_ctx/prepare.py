"""Stage fixed-size AnalogCtx training arrays from a signed physical roster."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analog_ctx.pack import MAX_ATOMS, pack_correspondence, pack_graphs, peak_features
from casmi.analogs import _clean
from casmi.chem import ELEMENTS, formula_vector, morgan_cache, pack_morgan, parse_formula, tanimoto
from casmi.compile_cache import grant
from casmi.spectra import SpectrumStore
from casmi.structure.graph import graph_cache
from scripts.analog_ctx.coverage import checked, exact_mass

DONORS = 4
CANDIDATES = 16
PEAKS = 32


@lru_cache(maxsize=4096)
def formula_counts(formula: str) -> np.ndarray:
    return formula_vector(parse_formula(formula))


def adduct(store: SpectrumStore, row: int) -> str:
    i = store.adduct_id[row]
    return store.adducts.names[i] if i >= 0 else ""


class AlignmentReader:
    def __init__(self, query: SpectrumStore, library: SpectrumStore):
        self.query, self.library = query, library
        self.cleaned = lru_cache(maxsize=4096)(self._cleaned)

    def _cleaned(self, is_query: bool, row: int) -> np.ndarray:
        store = self.query if is_query else self.library
        return _clean(*store.peaks(row), store.precursor_mz[row])

    def read(self, query_row: int, donor_row: int, formula: str, ref_formula: str) -> tuple[np.ndarray, np.ndarray]:
        q, d = self.query, self.library
        qprec, dprec = float(q.precursor_mz[query_row]), float(d.precursor_mz[donor_row])
        features = peak_features(self.cleaned(True, query_row), self.cleaned(False, donor_row), qprec, dprec,
                                 adduct(q, query_row), adduct(d, donor_row),
                                 exact_mass(formula) - exact_mass(ref_formula), PEAKS)
        return features, formula_counts(formula) - formula_counts(ref_formula)


def graph_columns(drawings: pl.Series, workers: int) -> tuple[tuple[np.ndarray, ...], dict]:
    cache = graph_cache()
    rows = cache.rows(drawings, workers=workers)
    if (rows < 0).any():
        raise ValueError("a drawing lacks a registered graph record")
    source = cache.columns()
    offsets = source["atom_off"]
    width = min(MAX_ATOMS, max(16, 16 * int(np.ceil((offsets[rows + 1] - offsets[rows]).max() / 16))))
    result = pack_graphs(rows, source["atom"], source["atom_off"], source["bond"], source["bond_feat"],
                         source["bond_off"], width)
    return result, {"store": cache.root.name, "cache_generation": cache.generation(), "atom_width": width,
                    "graphs": len(rows), "unsupported": int((result[1] == 0).sum())}


def write_arrays(out: Path, arrays: dict[str, np.ndarray]) -> dict:
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    return {name: receipt.file_digest(out / f"{name}.npy") for name in arrays}


def build(data: Path, source: Path, out: Path, workers: int) -> dict:
    descriptor = source / "training-refs.json"
    meta = json.loads(descriptor.read_text())
    tables = {k: pl.read_parquet(checked(source / k, sig)) for k, sig in meta["outputs"].items()}
    queries = tables["queries.parquet"].sort("qid")
    cands = tables["candidates.parquet"].sort(["qid", "slot"])
    hits = (tables["hits.parquet"].sort(["qid", "sim", "mol_id"], descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(DONORS))
    if cands.group_by("qid").len()["len"].max() > CANDIDATES:
        raise ValueError("a training list exceeds the prepared batch width")

    drawings = pl.concat([cands["smiles"], hits["smiles"]]).unique().sort()
    rows = {name: ix for ix, name in enumerate(drawings)}
    atoms, n_atoms, adjacent, bonds, hashes = graph = graph_columns(drawings, workers)[0]
    if len(atoms) != drawings.len():
        raise ValueError("drawing roster and packed graph rows differ")
    fp_cache = morgan_cache()
    fp_rows = fp_cache.rows(drawings, workers=workers)
    fpi, _, fpo = fp_cache.arrays()
    fps = pack_morgan(fpi, fpo, fp_rows)
    n = len(queries)
    candidates = np.full((n, CANDIDATES), -1, np.int32)
    donors = np.full((n, DONORS), -1, np.int32)
    selected_donor = np.full((n, DONORS), -1, np.int64)
    peak = np.zeros((n, DONORS, PEAKS, 11), np.float16)
    peak_len = np.zeros((n, DONORS), np.uint8)
    delta = np.zeros((n, DONORS, len(ELEMENTS)), np.int16)
    eligibility = np.zeros((n, CANDIDATES, DONORS), bool)
    radii = np.zeros((n, DONORS), np.float32)
    read = AlignmentReader(SpectrumStore(data / "corpus/spectra_store"), SpectrumStore(data / "library/spectra_store"))
    candidate_groups = cands.partition_by("qid", as_dict=True)
    donor_groups = hits.partition_by("qid", as_dict=True)
    for row, (qid, formula) in enumerate(queries.select("qid", "formula").iter_rows()):
        group = candidate_groups[qid,]
        if group["slot"][0] != 0 or group["formula"].n_unique() != 1 or group["formula"][0] != formula:
            raise ValueError("staged list lacks a truth or shares more than one formula")
        for c, drawing in enumerate(group["smiles"]):
            candidates[row, c] = rows[drawing]
        for k, hit in enumerate(donor_groups.get((qid,), hits.head(0)).iter_rows(named=True)):
            d = donors[row, k] = rows[hit["smiles"]]
            selected_donor[row, k] = hit["lib_row"]
            features, delta[row, k] = read.read(hit["query_row"], hit["lib_row"], formula, hit["formula"])
            peak[row, k, :len(features)] = features
            peak_len[row, k] = len(features)
            eligibility[row, :len(group), k] = group["metric_key"].ne(hit["metric_key"]).to_numpy()
            radii[row, k] = tanimoto(fps[candidates[row, 0]:candidates[row, 0] + 1], fps[d:d + 1])[0, 0]
    numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
    mapping, changed = pack_correspondence(candidates, donors, eligibility, *graph)
    truth_valid = n_atoms[candidates[:, 0]] > 0
    neg_valid = ((candidates[:, 1:] >= 0) & (n_atoms[candidates[:, 1:].clip(min=0)] > 0)).sum(-1)
    keep = np.flatnonzero(truth_valid & (neg_valid >= 4))
    if len(keep) == 0:
        raise ValueError("no training lists with usable truth and hard rivals")
    arrays = {"atoms": atoms, "n_atoms": n_atoms, "adjacent": adjacent, "bonds": bonds}
    batch = {"candidate": candidates, "donor": donors, "peaks": peak, "peak_len": peak_len, "delta": delta,
             "eligible": eligibility, "map": mapping, "changed": changed, "radii": radii, "lib_row": selected_donor}
    arrays.update({name: value[keep] for name, value in batch.items()})
    arrays["qid"] = queries["qid"].to_numpy()[keep]
    return {"roster": receipt.file_digest(descriptor), "queries": len(keep), "graphs": len(atoms),
            "atom_width": atoms.shape[1], "supported_donor_lists": int((peak_len[keep] > 0).any(-1).sum()),
            "mapped_pairs": int((mapping[keep] >= 0).any(-1).sum()), "sources": receipt.source_digests(),
            "outputs": write_arrays(out, arrays)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--refs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".prepare-") as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), args.refs, stage, grant())
        result["usage"] = scope.report()
        receipt.write(stage / "training-pack.json", result)
        stage.rename(args.out)
    print(json.dumps({k: v for k, v in result.items() if k not in ("outputs", "sources")}, indent=2))


if __name__ == "__main__":
    main()
