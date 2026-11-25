"""Prepare physical analog context for frozen np500, H1 and W1 rosters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analog_ctx.pack import pack_flat_correspondence
from casmi.analogs import search_analogs
from casmi.chem import ELEMENTS, metric_keys, morgan_cache, pack_morgan, tanimoto
from casmi.compile_cache import grant
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from scripts.analog_ctx.coverage import H1, NP500, PANELS_INPUT, SIMDATA, checked, index_for, panel_inputs, reference_guard, spectrum_inputs
from scripts.analog_ctx.prepare import AlignmentReader, DONORS, PEAKS, graph_columns, write_arrays

KEY = ["qid", "ik14"]
W1 = Path("tmp/inverse2_20261121/shortlist/roster.parquet")
W1_KEYS = Path("tmp/ranker_20261121/rows_full.parquet")
SHARD_ROWS = 50_000


def inputs_for(data: Path, name: str, inputs: dict) -> tuple[pl.DataFrame, pl.DataFrame, Path]:
    if name == "w1":
        queries = read_queries(data / "splits/queries.parquet")
        rows = pl.read_parquet(data / W1)
        keys = pl.read_parquet(data / W1_KEYS, columns=[*KEY, "mkey"])
        if not rows.select(KEY).equals(keys.select(KEY)):
            raise ValueError("W1 physical roster and metric-key anchor have different row order")
        rows = rows.with_columns(keys["mkey"].cast(pl.String).replace("", None))
        inputs["roster"] = receipt.file_digest(data / W1)
        inputs["keys"] = receipt.file_digest(data / W1_KEYS)
        return queries, rows, data / "corpus/spectra_store"
    panel = "np500" if name == "np500-perm" else name
    directory = data / SIMDATA / PANELS_INPUT[panel][0]
    queries, spectrum = panel_inputs(data, panel, inputs)
    rows = pl.read_parquet(directory / "panel.parquet")
    if panel == "np500":
        rows = rows.join(queries.select("qid", "formula"), on="qid", validate="m:1")
    else:
        formulas = data / H1 / "run/stage2/3308800-0.parquet"
        columns = pl.read_parquet(formulas, columns=[*KEY, "formula", "anb_wmean", "omni_total"])
        rows = rows.join(columns, on=KEY, validate="1:1")
        inputs["h1_archive"] = receipt.file_digest(formulas)
    if name == "np500-perm":
        perm = data / NP500 / "queries_perm.parquet"
        queries = queries.drop("spectra").join(read_queries(perm), on="qid", validate="1:1")
        inputs["permutation"] = receipt.file_digest(perm)
    return queries, rows, spectrum


def donors_for(data: Path, coverage: Path, name: str, queries: pl.DataFrame, qstore: SpectrumStore,
               library: SpectrumStore, inputs: dict, workers: int) -> pl.DataFrame:
    if name in ("np500", "h1"):
        manifest = json.loads((coverage / "coverage.json").read_text())
        filename = f"{name}-donors.parquet"
        inputs["donors"] = manifest["outputs"][filename]
        return pl.read_parquet(checked(coverage / filename, inputs["donors"])).select(
            "qid", "mol_id", "query_row", "lib_row", "sim", "metric_key",
            smiles="ref_smiles", formula="ref_formula",
        )
    protected = {n: panel_inputs(data, n, inputs) for n in PANELS_INPUT}
    refs, blocked, guard = reference_guard(data, library, protected, workers)
    inputs["guard"] = guard
    index = index_for(data, library)
    inputs["index_generation"] = index.path.name
    hits = search_analogs(queries.select("qid", "spectra"), qstore, index, workers, k_analogs=25,
                          rows=True, query_rows=True, exclude_index_rows=np.flatnonzero(blocked))
    if blocked[hits["lib_row"].to_numpy()].any():
        raise ValueError("evaluation retrieval returned an embargoed reference")
    return (hits.join(refs.select("mol_id", "metric_key", "smiles", "formula").cast({"mol_id": pl.Int64}),
                      on="mol_id", validate="m:1")
            .sort(["qid", "sim", "mol_id"], descending=[False, True, False])
            .unique(["qid", "metric_key"], keep="first", maintain_order=True))


def guarded_anb(rows: pl.DataFrame, hits: pl.DataFrame, workers: int) -> np.ndarray:
    names = pl.concat([rows["smiles"], hits["smiles"]]).unique().sort()
    cache = morgan_cache()
    indices = cache.rows(names, workers=workers)
    idx, _, off = cache.arrays()
    fps = pack_morgan(idx, off, indices)
    fp = dict(zip(names, np.arange(len(names)), strict=True))
    hits_by_query = hits.partition_by("qid", as_dict=True)
    score = []
    for c in rows.partition_by("qid", maintain_order=True):
        d = hits_by_query.get((c["qid"][0],))
        if d is None:
            score.append(np.full(len(c), np.nan))
            continue
        cs, ds = [fp[s] for s in c["smiles"]], [fp[s] for s in d["smiles"]]
        valid = c["mkey"].to_numpy()[:, None] != d["metric_key"].to_numpy()
        weight = d["sim"].to_numpy()[None, :] ** 4 * valid
        sim = tanimoto(fps[cs], fps[ds])
        denom = weight.sum(-1)
        score.append(np.divide((sim * weight).sum(-1), denom, out=np.full(len(c), np.nan), where=denom > 0))
    return np.concatenate(score)


def stage_chunk(rows: pl.DataFrame, hits: pl.DataFrame, align: AlignmentReader, out: Path, workers: int) -> dict:
    contexts = rows.select("qid", "formula").unique(maintain_order=True).with_row_index("context")
    selected = (hits.join(contexts.select("qid").unique(), on="qid", how="semi")
                .sort(["qid", "sim", "mol_id"], descending=[False, True, False])
                .group_by("qid", maintain_order=True).head(DONORS))
    drawings = pl.concat([rows["smiles"], selected["smiles"]]).unique().sort()
    record = {s: i for i, s in enumerate(drawings)}
    graph, graph_meta = graph_columns(drawings, workers)
    atoms, n_atoms, adjacent, bonds, _ = graph
    if len(drawings) != len(atoms):
        raise ValueError("graph drawing map has changed")
    n = len(contexts)
    donors = np.full((n, DONORS), -1, np.int32)
    peaks = np.zeros((n, DONORS, PEAKS, 11), np.float16)
    peak_len = np.zeros((n, DONORS), np.uint8)
    delta = np.zeros((n, DONORS, len(ELEMENTS)), np.int16)
    dkeys = np.full((n, DONORS), b"", dtype="S14")
    dgroups = selected.partition_by("qid", as_dict=True)
    for c, qid, formula in contexts.iter_rows():
        group = dgroups.get((qid,))
        if group is None:
            continue
        for k, hit in enumerate(group.iter_rows(named=True)):
            donors[c, k] = record[hit["smiles"]]
            dkeys[c, k] = hit["metric_key"].encode("ascii")
            f, delta[c, k] = align.read(hit["query_row"], hit["lib_row"], formula, hit["formula"])
            peaks[c, k, :len(f)] = f
            peak_len[c, k] = len(f)
    at = rows.select("qid", "formula").join(contexts, on=["qid", "formula"], validate="m:1",
                                           maintain_order="left")["context"].to_numpy()
    cidx = np.fromiter((record[s] for s in rows["smiles"]), np.int32, len(rows))
    keys = np.asarray(rows["mkey"].fill_null(""), dtype="S14")
    eligible = (donors[at] >= 0) & (keys[:, None] != dkeys[at]) & rows["context_valid"].to_numpy()[:, None]
    mapping, changed = pack_flat_correspondence(cidx, at, donors, eligible, *graph)
    out.mkdir()
    arrays = {"atoms": atoms, "n_atoms": n_atoms, "adjacent": adjacent, "bonds": bonds, "candidate": cidx,
              "context": at.astype(np.int32), "donor": donors, "peaks": peaks, "peak_len": peak_len, "delta": delta,
              "eligible": eligible, "map": mapping, "changed": changed}
    return {"rows": len(rows), "contexts": n, "graph": graph_meta, "output": write_arrays(out, arrays),
            "mapped_pairs": int((mapping >= 0).any(-1).sum())}


def rekey_w1(rows: pl.DataFrame, workers: int) -> pl.DataFrame:
    idx = np.flatnonzero(rows["mkey"].is_null().to_numpy())
    keys = rows["mkey"].to_numpy().copy()
    if len(idx):
        exact = np.char.decode(metric_keys(rows["smiles"].gather(idx), workers), "ascii")
        keys[idx] = np.where(exact == "", None, exact)
    return rows.with_columns(mkey=pl.Series(keys, dtype=pl.String)).with_columns(
        context_valid=pl.col("mkey").is_not_null(),
    )


def build(data: Path, coverage: Path, panel: str, out: Path, workers: int) -> dict:
    inputs = {}
    queries, rows, spectrum = inputs_for(data, panel, inputs)
    rows = rows.sort(KEY)
    library = SpectrumStore(data / "library/spectra_store")
    query = SpectrumStore(spectrum)
    inputs["reference_spectrum_payload"] = spectrum_inputs(library.path)
    inputs["query_spectrum_payload"] = spectrum_inputs(query.path)
    hits = donors_for(data, coverage, panel, queries, query, library, inputs, workers)
    print(f"{panel}: {len(rows):,} candidates, {len(hits):,} physical donor hits", flush=True)
    if panel == "w1":
        rows = rekey_w1(rows, workers)
    else:
        rows = rows.with_columns(context_valid=pl.lit(True))
    if panel == "np500":
        rows = rows.with_columns(anb_wmean=pl.Series(guarded_anb(rows, hits, workers)))
    serial = rows.select(*KEY, "mkey", "formula", *[k for k in ("is_true", "anb_wmean", "omni_total") if k in rows.columns])
    serial.write_parquet(out / "rows.parquet")
    hits.select("qid", "mol_id", "lib_row", "query_row", "sim", "metric_key").write_parquet(out / "donors.parquet")
    numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
    align = AlignmentReader(query, library)
    shards = {}
    for lo in range(0, len(rows), SHARD_ROWS):
        name = f"{lo // SHARD_ROWS:03d}"
        shard = rows.slice(lo, SHARD_ROWS)
        shards[name] = stage_chunk(shard, hits, align, out / name, workers)
        print(f"{panel}/{name}: {len(shard):,} rows, {shards[name]['mapped_pairs']:,} mapped pairs", flush=True)
    return {"panel": panel, "rows": len(rows), "shards": shards, "inputs": inputs,
            "roster": receipt.file_digest(out / "rows.parquet"), "donors": receipt.file_digest(out / "donors.parquet"),
            "sources": receipt.source_digests()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("np500", "np500-perm", "h1", "w1"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--coverage", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".eval-pack-") as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), args.coverage, args.panel, stage, grant())
        result["usage"] = scope.report()
        receipt.write(stage / "eval-pack.json", result)
        stage.rename(args.out)


if __name__ == "__main__":
    main()
