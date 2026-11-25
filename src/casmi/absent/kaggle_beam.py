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
LIVE_FORMAT = "casmi.c3.served-only-shadow.v1"
FOUNDER_COLUMNS = ("qid", "source", "rank", "mkey", "smiles")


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


def served_founders(incumbent: pl.LazyFrame, qids: pl.LazyFrame, workers: int) -> pl.DataFrame:
    """Take eight distinct eligible DB keys in the full incumbent rank order."""
    eligible = (incumbent.filter(pl.col("db_eligible").fill_null(False) & pl.col("score").is_finite()
                                 & (pl.col("smiles").str.len_bytes() > 0))
                .cast({"qid": pl.Int64}).join(qids, on="qid", how="semi"))
    columns = [*KEYS, "score", "smiles"]
    signed_keys = "mkey" in eligible.collect_schema()
    rows = (eligible.select(*columns, *(["mkey"] if signed_keys else []))
            .sort("qid", "score", "ik14", descending=[False, True, False]).collect())
    valid = pl.col("mkey").str.contains(r"^[A-Z]{14}$")
    cap = LANE_LIMITS["db_w1_historical"]
    if not signed_keys:
        def keyed(frame: pl.DataFrame) -> pl.DataFrame:
            return frame.with_columns(mkey=pl.Series(metric_keys(frame["smiles"], workers), dtype=pl.Binary).cast(pl.String))

        # Resolve the common prefix first. Only bags with fewer than eight valid keys need any tail keys.
        position = pl.col("ik14").cum_count().over("qid")
        ordered = rows.with_columns(position=position)
        head = keyed(ordered.filter(pl.col("position") <= 2 * cap))
        needs_tail = head.group_by("qid").agg(pl.col("mkey").filter(valid).n_unique()).filter(pl.col("mkey") < cap)
        tail = ordered.filter(pl.col("position") > 2 * cap).join(needs_tail.select("qid"), on="qid", how="semi")
        rows = pl.concat([head, keyed(tail)]).sort("qid", "position") if tail.height else head
    return (rows.filter(valid)
            .unique(["qid", "mkey"], keep="first", maintain_order=True)
            .group_by("qid", maintain_order=True).head(cap)
            .with_columns(source=pl.lit("db_w1_historical"),
                          rank=pl.col("mkey").cum_count().over("qid").cast(pl.Int64))
            .select(*FOUNDER_COLUMNS))


def shadow(scores: pl.DataFrame, slate: pl.DataFrame, candidates: pl.LazyFrame, bags: pl.DataFrame,
           founders: pl.LazyFrame, store: SpectrumStore, *, budget_pct: int, workers: int,
           incumbent: pl.LazyFrame | None = None, served_only: bool = False,
           ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the gated requests and only the changed mixed bags. Founders are already copy-screened."""
    if served_only and incumbent is None:
        raise ValueError("served-only founders require the full permitted incumbent ranking")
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

    founders = (founders.select(*FOUNDER_COLUMNS).cast({"qid": pl.Int64, "rank": pl.Int64})
                .join(qids, on="qid", how="semi").collect())
    if served_only:
        if not (founders["source"] == "spectral").fill_null(False).all():
            raise ValueError("served-only founders accept only guarded spectral rows alongside the live DB lane")
        founders = pl.concat([served_founders(incumbent, qids, workers), founders])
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


def counted_generation(pack: Path) -> dict:
    from casmi.omni.startup import file_identity

    return {name: file_identity(pack / name) for name in ("table.parquet", "queries.parquet", "row_refs.npy", "build.json")}


def publish_live_inputs(out: Path, pack: Path, proposals: pl.DataFrame, scores: Path, slate: Path,
                        incumbent: Path, queries: Path, spectra: Path, reference_root: Path, hybrid_manifest: Path,
                        library: dict, generation: dict) -> str:
    """Export the scored slate and guarded donors before their temporary pack closes."""
    metadata = library["library_sidecar"] / "manifest.json"
    raw = metadata.read_bytes()
    if hashlib.sha256(raw).hexdigest() != library["library_sha"]:
        raise ValueError("beam donors do not bind the scored library manifest")
    binding = json.loads(raw)["inputs"]
    if binding["nomination"] != receipt.file_digest(slate):
        raise ValueError("beam slate differs from the scored library nomination")
    reference_store = reference_root / "spectra_store"
    hybrid = json.loads(hybrid_manifest.read_text())
    if (binding["retrieval"]["hybrid_manifest"] != receipt.file_digest(hybrid_manifest)
            or hybrid["queries"] != receipt.file_digest(queries)
            or hybrid["query"] != _store_stamp(spectra) or hybrid["reference"] != _store_stamp(reference_store)):
        raise ValueError("beam founders or acquisitions differ from the guarded hybrid search")
    tables = {}
    for name in ("bags.parquet", "donors.parquet", "reference_structures.parquet"):
        path = library["library_inputs"] / name
        if binding[name] != receipt.file_digest(path):
            raise ValueError(f"beam reference does not bind {name}")
        tables[name] = pl.read_parquet(path)
    donors = tables["donors.parquet"].filter(pl.col("rank") < LANE_LIMITS["spectral"]).rename({"bag_id": "qid"})
    owners = (pl.scan_parquet(reference_store / "meta.parquet", row_index_name="lib_row")
              .select(pl.col("lib_row", "mol_id").cast(pl.Int64))
              .filter(pl.col("lib_row").is_in(donors["lib_row"].cast(pl.Int64).implode())).collect())
    refs = tables["reference_structures.parquet"].select(pl.col("mol_id").cast(pl.Int64),
                                                         "formula", "smiles", key="metric_key")
    founders = (donors.cast({"lib_row": pl.Int64}).join(owners, on="lib_row", how="left", validate="m:1")
                .join(refs, on=["mol_id", "key", "formula"], how="left", validate="m:1")
                .select(pl.col("qid").cast(pl.Int64), source=pl.lit("spectral"),
                        rank=pl.col("rank").cast(pl.Int64) + 1, mkey="key", smiles="smiles"))
    if founders["smiles"].null_count():
        raise ValueError("beam donor drawing does not match its physical reference owner")

    keys = pl.read_parquet(slate, columns=list(KEYS))
    rows = pl.read_parquet(pack / "table.parquet", columns=[*KEYS, "row", "formula", "ok"])
    candidates = (keys.cast(rows.select(KEYS).schema).join(rows, on=KEYS, how="left", validate="1:1")
                  .join(proposals.select(*KEYS, "smiles").cast(rows.select(KEYS).schema), on=KEYS, how="left",
                        validate="1:1", maintain_order="left"))
    if not candidates["ok"].fill_null(False).all() or candidates["smiles"].null_count():
        raise ValueError("beam candidates differ from the scoring geometry")
    queries = pl.read_parquet(queries, columns=["qid"])
    counted = pl.read_parquet(pack / "queries.parquet", columns=["qid", "spectra"])
    bags = queries.join(counted.cast(queries.schema), on="qid", how="left", validate="1:1")
    scored = bags.join(keys.select("qid").cast(queries.schema).unique(), on="qid", how="semi")
    signed = tables["bags.parquet"].rename({"bag_id": "qid"}).select("qid", "spectra").cast(bags.schema).sort("qid")
    if not scored.with_columns(pl.col("spectra").list.sort()).sort("qid").equals(signed):
        raise ValueError("beam acquisitions differ from the scored library bags")
    files = {"scores": scores, "slate": slate, "incumbent": incumbent}
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        staged = Path(scratch) / "export"
        staged.mkdir()
        for name, frame in (("bags", bags), ("candidates", candidates.drop("ok")), ("founders", founders)):
            files[name] = staged / f"{name}.parquet"
            frame.write_parquet(files[name])
        write_to = staged / "input.json"
        sealed = input_binding(files, spectra)
        if (sealed["spectra"] != hybrid["query"] or _store_stamp(reference_store) != hybrid["reference"]
                or counted_generation(pack) != generation):
            raise ValueError("physical inputs changed during beam export")
        receipt.write(write_to, sealed)
        sha = receipt.file_digest(write_to)["sha256"]
        staged.rename(out)
    return sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "slate", "candidates", "bags", "founders", "spectra", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--incumbent", type=Path, help="Full pre-IsoFormer ranking used to choose the beam formula")
    ap.add_argument("--served-only", action="store_true", help="Derive K8 DB founders from the incumbent; founders supplies K4 spectral")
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
        incumbent=pl.scan_parquet(a.incumbent) if a.incumbent is not None else None, served_only=a.served_only,
    )
    if _store_stamp(a.spectra) != actual["spectra"]:
        raise ValueError("the physical spectrum store changed during nomination")
    binding = receipt.receipt({}, {"format": "casmi.c3.kaggle-shadow.v1", "budget_pct": a.budget_pct, "wave": WAVE,
                                   "served_only": a.served_only})
    binding["inputs"]["manifest"] = digest
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.out.parent, prefix=f".{a.out.name}-") as scratch:
        staged = Path(scratch) / "result"
        staged.mkdir()
        gate.write_parquet(staged / "gate.parquet")
        mixed.write_parquet(staged / "mixed.parquet")
        (staged / "input.json").write_bytes(manifest)
        binding["outputs"] = {name: receipt.file_digest(staged / name) for name in ("gate.parquet", "mixed.parquet")}
        receipt.write(staged / "beam.json", binding)
        staged.rename(a.out)


if __name__ == "__main__":
    main()
