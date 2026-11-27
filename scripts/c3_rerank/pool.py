"""Bind frozen generator hypotheses and the acquisitions used to propose them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.holdout import queries as holdout_queries
from casmi.spectra import SpectrumStore
from scripts.c3_rerank import w1

PORTFOLIO = Path("tmp/writer_analog_20261124/c3_portfolio_v4_24k/portfolio")
WRITER = Path("tmp/writer_analog_20261124/wpack2_p128_guarded")
HOLDOUT = Path("aligned/holdouts/novel_z.parquet")
NP = Path("tmp/verifier_20261122/np500")
RAW = {
    "np500": Path("bench/np-series/input-v1/input/spectra_store"),
    "clean_z": Path("corpus/spectra_store"),
    "w1": Path("corpus/spectra_store"),
}
W1 = Path("tmp/c3_open_20261126")
PANELS = ("np500", "clean_z", "w1")
DEPTHS = (16, 48)
ID = ("panel", "qid", "ik14")
ROSTER = ("panel", "qid", "spectra")
NSCANS = 9


def numeric(sc: pl.Expr) -> pl.Expr:
    return pl.when(sc.is_finite()).then(sc).otherwise(None).cast(pl.Float64)


def clean_z_scans(data: Path) -> pl.DataFrame:
    """Map the writer's query rows to the original corpus spectrum IDs."""
    from types import SimpleNamespace

    base = data / WRITER
    mapping = pl.read_parquet(base / "spectra.parquet", columns=["spec_id"]).to_series().to_numpy()
    molecules = pl.read_parquet(base / "molecules.parquet", columns=["mol_id", "spellings"])
    owner = np.load(base / "s_mol.npy", allow_pickle=False, mmap_mode="r")
    domain = np.load(base / "s_domain.npy", allow_pickle=False, mmap_mode="r")
    if len(mapping) != len(owner) or len(owner) != len(domain):
        raise ValueError("writer scan map disagrees with its acquisition rows")
    pack = SimpleNamespace(molecules=molecules, s_mol=owner, s_domain=domain)
    held = holdout_queries(pack, data / HOLDOUT).filter(pl.col("pool").is_in(["z_np", "z_other"]))
    raw = [mapping[np.asarray(scans[:NSCANS], np.int64)].astype(np.int64).tolist() for scans in held["spectra"]]
    result = held.select(pl.col("qid").cast(pl.UInt32), "pool", "mol_id").with_columns(
        pl.Series("spectra", raw, dtype=pl.List(pl.Int64)),
    )
    corpus = SpectrumStore(data / RAW["clean_z"])
    for mol, scans in result.select("mol_id", "spectra").iter_rows():
        if not scans or not np.all(corpus.mol_id[scans] == mol):
            raise ValueError("writer clean_z acquisition belongs to a different corpus owner")
    return result


def portfolio(data: Path, panel: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    folder = data / PORTFOLIO
    meta = pl.read_parquet(folder / f"{panel}_meta.parquet").cast({"qid": pl.UInt32})
    if panel == "np500":
        q = pl.read_parquet(data / NP / "queries.parquet", columns=["qid", "spectra"]).cast({"qid": pl.UInt32})
        store = SpectrumStore(data / RAW[panel])
        ss = [[s for s in scans[:NSCANS] if store.adduct_id[s] >= 0] for scans in q["spectra"]]
        q = q.with_columns(pl.Series("spectra", ss, dtype=pl.List(pl.Int64)))
    else:
        q = clean_z_scans(data)
        fields = ["qid", "pool", "mol_id"]
        if not q.select(fields).cast(meta.select(fields).schema).sort("qid").equals(meta.select(fields).sort("qid")):
            raise ValueError("rebuilt clean_z queries differ from the writer portfolio")
    if not q.select("qid").sort("qid").equals(meta.select("qid").sort("qid")):
        raise ValueError("the portfolio and physical query rosters differ")
    label = pl.lit(panel).alias("panel")
    # The audited output names its competition metric key ik14. Canonicalization
    # inserted exactly one representative per key before this materialized read.
    rows = (pl.read_parquet(folder / f"{panel}_w0p00_canon.parquet")
            .cast({"qid": pl.UInt32}).with_columns(label, key=pl.col("ik14"),
                                                  writer=numeric(pl.col("writer_canon"))))
    if rows.select(ID).is_duplicated().any() or rows["key"].null_count() or not rows["key"].str.contains(r"^[A-Z]{14}$").all():
        raise ValueError("invalid exact-key portfolio candidates")
    if rows.join(q.select("qid"), on="qid", how="anti").height:
        raise ValueError("a generated candidate is outside the frozen panel")
    rows = (rows.sort("qid", "writer", "key", descending=[False, True, False], nulls_last=True)
            .with_columns(writer_rank=pl.col("key").cum_count().over("qid")))
    if rows["writer_rank"].max() > max(DEPTHS):
        raise ValueError("portfolio exceeds the archived 48-key width")
    return rows, q.with_columns(label).select(ROSTER)


def load_w1(data: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    candidates = w1.candidate_pool(data).with_columns(
        panel=pl.lit("w1"), ik14=pl.col("key"), writer=pl.col("p_hit"),
    )
    strict = pl.read_parquet(data / W1 / "oof_features/requests.parquet", columns=["qid", "spectra"])
    ordered = strict.join(candidates.select("qid").unique(), on="qid", how="semi")
    expected = candidates.select("qid", "spectra").unique().sort("qid")
    if not ordered.cast(expected.schema).sort("qid").equals(expected):
        raise ValueError("W1 candidates changed the authorized spectra")
    # Use the full strict request roster even for queries without proposals.
    plans = pl.read_parquet(data / W1 / "oof_final/writer-multi-guarded.parquet", columns=["qid"])
    queries = plans.join(strict, on="qid", how="left", validate="1:1").with_columns(panel=pl.lit("w1")).select(ROSTER)
    if queries.height != 549 or queries["spectra"].null_count():
        raise ValueError("missing W1 acquisitions for a routed query")
    return candidates.filter(pl.col("writer_rank") <= max(DEPTHS)), queries


def prepare(data: Path, out: Path) -> dict:
    selected = (*ID, "key", "smiles", "formula", "writer_rank", "writer")
    with usage.Scope() as scope:
        slabs, queries = zip(*(portfolio(data, p) if p != "w1" else load_w1(data) for p in PANELS), strict=True)
        rows = pl.concat([t.select(selected).cast({"writer": pl.Float64}) for t in slabs]).sort("panel", "qid", "writer_rank")
        q = pl.concat([t.cast({"qid": pl.UInt32, "spectra": pl.List(pl.Int64)}) for t in queries]).sort("panel", "qid")
        if rows.select(ID).is_duplicated().any() or q.select("panel", "qid").is_duplicated().any():
            raise ValueError("duplicate candidate or acquisition roster identity")
        if rows.select("key", "smiles", "formula").null_count().sum_horizontal().item():
            raise ValueError("incomplete generated drawing")
        out.mkdir(parents=True, exist_ok=False)
        cfile, qfile = out / "pool.parquet", out / "queries.parquet"
        rows.write_parquet(cfile)
        q.write_parquet(qfile)
        paths = {
            **{f"{p}_{x}": data / PORTFOLIO / f"{p}_{x}.parquet" for p in PANELS[:2] for x in ("meta", "w0p00_canon")},
            "np500_queries": data / NP / "queries.parquet",
            "clean_z_holdout": data / HOLDOUT,
            "writer_map": data / WRITER / "spectra.parquet",
            **{f"writer_{k}": data / WRITER / k for k in ("fit_guard.json", "s_mol.npy", "s_domain.npy", "molecules.parquet")},
            "w1_features": data / W1 / "oof_features/features.json",
            "w1_placement": data / W1 / "oof_final/report.json",
        }
        counts = {}
        for panel, expected in zip(PANELS, (500, 738, 549), strict=True):
            keep = rows.filter(pl.col("panel") == panel)
            qr = q.filter(pl.col("panel") == panel)
            if qr.height != expected:
                raise ValueError("proposal request denominators changed")
            counts[panel] = {
                "rows": keep.height, "drawings": keep["smiles"].n_unique(), "queries": qr.height,
                "with_proposals": keep["qid"].n_unique(), "scans": int(qr["spectra"].list.len().sum()),
            }
        meta = receipt.receipt(paths, {"format": "frozen-c3-proposals-v1", "panels": counts, "scope": scope.report()})
        meta["outputs"] = {p.name: receipt.file_digest(p) for p in (cfile, qfile)}
    receipt.write(out / "pool.json", meta)
    print(json.dumps(meta["config"], indent=2), flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    prepare(args.data, args.out)


if __name__ == "__main__":
    main()
