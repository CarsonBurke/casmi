"""Joint incumbent and deeper Flash-Entropy cuts for live Iso-RAG."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi.analogs import K_SPECTRA, MODES, _clean, _pool, _search_chunk
from casmi.spectra import SpectrumStore


def search_analog_depths(queries: pl.DataFrame, qstore: SpectrumStore, index: Path, depths: tuple[int, ...],
                         workers: int, *, k_spectra: int = K_SPECTRA, rows: bool = False) -> tuple[pl.DataFrame, ...]:
    """Search once and reproduce each depth's per-scan cut before merging acquisitions."""
    depth = max(depths)
    if "exclude_mol" not in queries.columns:
        queries = queries.with_columns(exclude_mol=pl.lit(-1, pl.Int64))
    qs = (queries.select("qid", "spectra", "exclude_mol").explode("spectra", empty_as_null=False).drop_nulls("spectra")
          .rename({"spectra": "qidx"}).join(qstore.meta.with_row_index("qidx").select("qidx", "mode"), on="qidx"))
    schema = {"qid": queries.schema["qid"], "mol_id": pl.Int64, "sim": pl.Float32, "lib_row": pl.Int64}
    hits = [pl.DataFrame(schema=schema | {"slot": pl.UInt32})]
    with _pool(workers) as ex:
        for m in MODES:
            sub = qs.filter(pl.col("mode") == m)
            if sub.height == 0 or not (index / m / "mols.npy").exists():
                continue
            qidx = sub["qidx"].to_numpy()
            excl = sub["exclude_mol"].fill_null(-1).to_numpy()
            prec = qstore.precursor_mz[qidx].astype(float).tolist()
            peaks = [_clean(*qstore.peaks(int(i)), p) for i, p in zip(qidx, prec, strict=True)]
            chunks = [slice(a, a + 32) for a in range(0, len(qidx), 32)]
            results = ex.map(_search_chunk, [index / m] * len(chunks), [prec[c] for c in chunks], [peaks[c] for c in chunks],
                             [excl[c] for c in chunks], [k_spectra] * len(chunks), [depth] * len(chunks))
            mol, sim, pos = (np.concatenate(x) for x in zip(*results, strict=True))
            lib_row = np.load(index / m / "rows.npy")[pos.ravel()]  # padding (-1) reads any row; dropped below
            hits.append(pl.DataFrame({"qid": np.repeat(sub["qid"].to_numpy(), depth), "mol_id": mol.ravel(),
                                      "sim": sim.ravel(), "lib_row": lib_row.astype(np.int64),
                                      "slot": np.tile(np.arange(depth, dtype=np.uint32), len(mol))
                                      }).cast({"qid": queries.schema["qid"]}))
    eligible = pl.concat(hits).filter(pl.col("mol_id") >= 0)

    def best(k: int) -> pl.DataFrame:
        selected = eligible if k == depth else eligible.filter(pl.col("slot") < k)
        return (selected.group_by("qid", "mol_id")
                .agg(pl.col("lib_row").sort_by(["sim", "lib_row"], descending=[True, False]).first(), pl.col("sim").max())
                .sort(["qid", "sim", "mol_id"], descending=[False, True, False])
                .group_by("qid", maintain_order=True).head(k)
                .select("qid", "mol_id", "sim", *(["lib_row"] if rows else [])))

    return tuple(best(k) for k in depths)
