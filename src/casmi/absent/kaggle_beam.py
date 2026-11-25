"""Run the bounded C3 shadow policy on an already scored, physically ordered slate."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt
from casmi.absent.evolve import Parent, prepare_parents
from casmi.absent.live_beam import BeamPolicy, BeamRequest, nominate_batch
from casmi.aligned.serve import top_formulas
from casmi.analogs import _clean
from casmi.chem import metric_keys
from casmi.compile_cache import pool_size
from casmi.data.library import STORE_FILES
from casmi.spectra import SpectrumStore

KEYS = ("qid", "ik14")
LANE_LIMITS = {"db_spec2fp": 8, "db_w1_historical": 8, "spectral": 4}
POLICY = BeamPolicy(threshold=0.0, complete_open=False)
ROW = {"qid": pl.Int64, "ik14": pl.String, "rank": pl.UInt32, "row": pl.Int64, "key": pl.String,
       "smiles": pl.String, "formula": pl.String, "generated": pl.Boolean}
WAVE = 16
INPUT_FORMAT = "casmi.c3.kaggle-beam-input.v1"


def route(scores: pl.DataFrame, slate: pl.DataFrame, bags: pl.DataFrame, budget_pct: int) -> pl.DataFrame:
    """Choose work by the original bag probability with a deterministic budget tie-break."""
    if not 1 <= budget_pct <= 100:
        raise ValueError("the live beam budget must be between 1 and 100 percent")
    ids = bags.select("qid")
    if ids["qid"].null_count() or ids["qid"].is_duplicated().any():
        raise ValueError("the query denominator must contain distinct physical bags")
    scores = scores.cast(slate.select(KEYS).schema).with_columns(pl.col("p_absent").fill_nan(None))
    if not scores.select(KEYS).equals(slate.select(KEYS)) or scores.select(KEYS).is_duplicated().any():
        raise ValueError("ABSENT scores must cover the exact nominee roster in order")
    ranked = (scores.group_by("qid").agg(p_absent=pl.col("p_absent").first(),
                                        probabilities=pl.col("p_absent").n_unique(),
                                        valid=pl.col("p_absent").is_between(0., 1.).fill_null(True).all())
              .cast(ids.schema))
    if (ranked.filter((pl.col("probabilities") != 1) | ~pl.col("valid")).height
            or ranked.join(ids, on="qid", how="anti").height):
        raise ValueError("each scored physical bag must have one finite ABSENT probability or all values missing")
    return (ranked.select("qid", "p_absent").drop_nulls("p_absent").sort("p_absent", "qid", descending=[True, False])
            .head(len(ids) * budget_pct // 100).with_row_index("gate_rank", offset=1))


def observations(store: SpectrumStore, scans: list[int]) -> list[tuple[str, np.ndarray]]:
    if not scans or len(set(scans)) != len(scans) or min(scans) < 0 or max(scans) >= len(store):
        raise ValueError("beam observations must reference distinct physical scans")
    return [(store.adducts.names[store.adduct_id[i]], _clean(*store.peaks(i), store.precursor_mz[i]))
            for i in scans[:9] if store.adduct_id[i] >= 0 and np.isfinite(store.precursor_mz[i])]


def shadow(scores: pl.DataFrame, slate: pl.DataFrame, candidates: pl.LazyFrame, bags: pl.DataFrame,
           founders: pl.LazyFrame, store: SpectrumStore, *, budget_pct: int, workers: int,
           incumbent: pl.LazyFrame | None = None
           ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the gated requests and only the changed mixed bags. Founders are already copy-screened."""
    gate = route(scores, slate, bags, budget_pct)
    if incumbent is None:
        acquisitions = bags.select("qid", "formula", "spectra")
    else:
        # Rank the full pre-IsoFormer pool, including drawings outside the nominated slate.
        pool = (incumbent.select(*KEYS, "score", "formula").cast({"qid": gate.schema["qid"]})
                .join(gate.select("qid").lazy(), on="qid", how="semi").collect())
        acquisitions = bags.select("qid", "spectra").join(top_formulas(pool), on="qid", how="left", validate="1:1")
    metadata = gate.join(acquisitions.select("qid", "formula", "spectra"),
                         on="qid", validate="1:1", maintain_order="left")
    ready = metadata.filter(pl.col("formula").str.len_bytes() > 0)
    if ready.is_empty():
        return metadata, pl.DataFrame(schema=ROW)
    workers = pool_size(workers)
    qids = ready.select(pl.col("qid").cast(pl.Int64)).lazy()
    shortlist = (slate.lazy().select(*KEYS, "nomination_rank").cast({"qid": pl.Int64})
                 .join(qids, on="qid", how="semi")
                 .join(candidates.select(*KEYS, "row", "formula", "smiles").cast({"qid": pl.Int64}),
                       on=KEYS, how="left", validate="1:1")
                 .sort("qid", "nomination_rank").collect())
    counts = shortlist.group_by("qid").agg(
        n=pl.len(), positions=pl.col("nomination_rank").n_unique(),
        first=pl.col("nomination_rank").min(), last=pl.col("nomination_rank").max(),
        complete=pl.all_horizontal(pl.col("smiles", "formula").is_not_null(),
                                   (pl.col("row") >= 0).fill_null(False)).all(),
    )
    if counts.filter((pl.col("n") != pl.col("positions")) | (pl.col("n") != pl.col("last"))
                     | (pl.col("n") > POLICY.width) | (pl.col("first") != 1) | ~pl.col("complete")).height:
        raise ValueError("each requested bag must carry dense ranks and readable candidate metadata")
    keys = metric_keys(shortlist["smiles"], workers)
    shortlist = (shortlist.with_columns(key=pl.Series(keys, dtype=pl.String), generated=pl.lit(False))
                 .rename({"nomination_rank": "rank"}).cast(ROW))
    if (not shortlist["key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or shortlist.select("qid", "key").is_duplicated().any()):
        raise ValueError("the incumbent nominee rows must resolve to distinct exact keys")

    founders = (founders.select("qid", "source", "rank", "mkey", "smiles").cast({"qid": pl.Int64})
                .join(qids, on="qid", how="semi").collect())
    if (founders.select("qid", "source", "rank").is_duplicated().any()
            or not founders.select((pl.col("rank").is_between(1, pl.col("source").replace_strict(
                LANE_LIMITS, default=0, return_dtype=pl.Int64))
                & pl.col("mkey").str.contains(r"^[A-Z]{14}$")
                & pl.col("smiles").str.len_chars().gt(0)).fill_null(False).all()).item()):
        raise ValueError("founders must preserve the guarded rank and identity of each tested lane")
    founders = (founders.sort("qid", "rank", "source", "mkey")
                .unique(["qid", "mkey"], keep="first", maintain_order=True))
    wires = prepare_parents(founders["smiles"].unique().to_list(), workers)
    by_query = {
        qid: [Parent(s, key, 1. / rank, wires[s]) for s, key, rank in found.select("smiles", "mkey", "rank").iter_rows()]
        for (qid,), found in founders.partition_by("qid", as_dict=True).items()
    }
    incumbents = shortlist.partition_by("qid", as_dict=True)
    requests = [
        BeamRequest(prob, formula, observations(store, scans), by_query.get(qid, ()),
                    incumbents[(qid,)]["key"].to_list())
        for qid, prob, formula, scans in ready.select("qid", "p_absent", "formula", "spectra").iter_rows()
    ]
    waves = batched(requests, WAVE)
    read = partial(nominate_batch, policy=POLICY)
    if workers == 1:
        results = [bag for wave in waves for bag in read(wave)]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("forkserver")) as pool:
            results = [bag for wave in pool.map(read, waves) for bag in wave]

    mixed = []
    for qid, request, result in zip(ready["qid"], requests, results, strict=True):
        if not result.nominees:
            continue
        incumbent = incumbents[(qid,)].select(*ROW)
        base = incumbent.head(result.keep)
        ids = set(incumbent["ik14"])
        generated = pl.DataFrame([
            (qid, "@live:" + item.key if item.key in ids else item.key, rank, -1,
             item.key, item.smiles, request.formula, True)
            for rank, item in enumerate(result.nominees, result.keep + 1)
        ], schema=ROW, orient="row")
        if generated.join(incumbent.select(KEYS), on=KEYS, how="semi").height:
            raise ValueError("a generated drawing ID collides with a physical incumbent row")
        mixed.append(pl.concat([base, generated]))
    return metadata, pl.concat(mixed).sort("qid", "rank") if mixed else pl.DataFrame(schema=ROW)


def _store_stamp(root: Path) -> dict:
    # The signed physical scan order stays in gate.parquet. Bind the mounted
    # generation without rereading whole peak arrays.
    stamps = {}
    for name in STORE_FILES:
        st = (root / name).stat()
        stamps[name] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    return stamps


def input_binding(sources: dict[str, Path], spectra: Path) -> dict:
    """Bind the already verified score, candidate, scan and founder generation as a single input."""
    return {"format": INPUT_FORMAT, "inputs": {name: receipt.file_digest(path) for name, path in sources.items()},
            "spectra": _store_stamp(spectra)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "slate", "candidates", "bags", "founders", "spectra", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--incumbent", type=Path, help="Full pre-IsoFormer ranking used to choose the beam formula")
    ap.add_argument("--input-manifest", type=Path, required=True)
    ap.add_argument("--input-sha256", required=True, help="Trusted digest of the pre-injection input manifest")
    ap.add_argument("--budget-pct", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    sources = {name: getattr(a, name) for name in ("scores", "slate", "candidates", "bags", "founders")}
    if a.incumbent is not None:
        sources["incumbent"] = a.incumbent
    manifest = a.input_manifest.read_bytes()
    digest = {"bytes": len(manifest), "sha256": hashlib.sha256(manifest).hexdigest()}
    actual = input_binding(sources, a.spectra)
    if digest["sha256"] != a.input_sha256 or json.loads(manifest) != actual:
        raise ValueError("inputs differ from the trusted pre-injection manifest")
    gate, mixed = shadow(
        pl.read_parquet(a.scores, columns=[*KEYS, "p_absent"]),
        pl.read_parquet(a.slate, columns=[*KEYS, "nomination_rank"]),
        pl.scan_parquet(a.candidates),
        pl.read_parquet(a.bags, columns=["qid", "spectra"] if a.incumbent is not None else ["qid", "formula", "spectra"]),
        pl.scan_parquet(a.founders), SpectrumStore(a.spectra), budget_pct=a.budget_pct, workers=a.workers,
        incumbent=pl.scan_parquet(a.incumbent) if a.incumbent is not None else None,
    )
    if _store_stamp(a.spectra) != actual["spectra"]:
        raise ValueError("the physical spectrum store changed during nomination")
    binding = receipt.receipt({}, {"format": "casmi.c3.kaggle-shadow.v1", "budget_pct": a.budget_pct, "wave": WAVE})
    binding["inputs"]["manifest"] = digest
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.out.parent, prefix=f".{a.out.name}-") as scratch:
        staged = Path(scratch) / "result"
        staged.mkdir()
        gate.write_parquet(staged / "gate.parquet")
        mixed.write_parquet(staged / "mixed.parquet")
        binding["outputs"] = {name: receipt.file_digest(staged / name) for name in ("gate.parquet", "mixed.parquet")}
        receipt.write(staged / "beam.json", binding)
        staged.rename(a.out)


if __name__ == "__main__":
    main()
