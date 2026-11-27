"""Evaluate frozen proposal order and fixed-score union rank without fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.metric import grouped_rr
from scripts.c3_rerank import w1
from scripts.c3_rerank.pool import DEPTHS, ID, NP, PORTFOLIO, numeric
from scripts.iso_unified.evaluate import paired

DB = Path("tmp/writer_analog_20261124/eval/analog_v4_24k/analog_mixed")
CLEAN_DRAW = Path("aligned/cands_holdout/table.parquet")
DB_PREFIX = 64
FUSION_OFFSET = 10.


def check(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != digest:
        raise ValueError(f"frozen input mismatch: {path}")
    return path


def starts(q: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.r_[True, q[1:] != q[:-1]]) if len(q) else np.zeros(0, np.int64)


def rr(rows: pl.DataFrame, meta: pl.DataFrame, score: str) -> np.ndarray:
    t = (rows.select("qid", "key", score).join(meta.select("qid", "truth_key"), on="qid", validate="m:1")
         .sort("qid"))
    ids = starts(t["qid"].to_numpy())
    answer = np.zeros(meta.height)
    if len(ids):
        label = (t["key"] == t["truth_key"]).to_numpy()
        values = t[score].cast(pl.Float64).to_numpy()
        values = np.where(np.isfinite(values), values, np.nan)
        got = grouped_rr(ids, label, values, t["key"].to_numpy())
        positions = np.searchsorted(meta["qid"].to_numpy(), t["qid"].to_numpy()[ids])
        answer[positions] = np.nan_to_num(got)
    return answer


def db_scores(data: Path, panel: str, meta: pl.DataFrame, reach: pl.DataFrame, inputs: dict) -> pl.DataFrame:
    """Keep enough DB keys to exactly price RR@25, including boundary ties."""
    from casmi.chem import metric_keys
    from casmi.e2s.isomers import IsomerStore

    raw = data / DB / ("np500_db.parquet" if panel == "np500" else "clean_z.parquet")
    where = data / (NP / "rows.parquet" if panel == "np500" else CLEAN_DRAW)
    inputs[f"{panel}_db"] = raw
    inputs[f"{panel}_db_drawings"] = where
    key = ["qid", "ik14"]
    candidates = (pl.scan_parquet(raw).select(*key, "is_true", writer=numeric(pl.col("writer_canon")))
                  .filter(~pl.col("is_true") & pl.col("writer").is_not_null())
                  .join(reach.lazy(), on="qid", how="semi")
                  .with_columns(db_order=pl.col("writer").rank("min", descending=True).over("qid"))
                  .filter(pl.col("db_order") <= DB_PREFIX).collect())
    n_candidates = candidates.height
    if panel == "np500":
        drawings = (pl.scan_parquet(where).filter(pl.col("pool") == "db")
                    .select(*key, "smiles").join(candidates.select(key).lazy(), on=key, how="semi").collect())
        candidates = candidates.join(drawings, on=key, validate="1:1")
        if candidates["smiles"].null_count():
            raise ValueError("NP500 writer DB candidate missing literal drawing")
        unique = candidates.select("smiles").unique()
        unique = unique.with_columns(pl.Series("key", metric_keys(unique["smiles"].to_list(), grant()).astype(str)))
        candidates = candidates.join(unique, on="smiles", validate="m:1")
    else:
        drawings = (pl.scan_parquet(where).select(*key, "row").join(
            candidates.select(key).lazy(), on=key, how="semi").collect())
        candidates = candidates.join(drawings, on=key, validate="1:1")
        ids = candidates["row"].to_numpy()
        store = IsomerStore.open(unmasked=True)
        if (ids < 0).any() or not np.array_equal(store.ik14[ids].astype(str), candidates["ik14"].to_numpy()):
            raise ValueError("clean_z DB scan no longer maps to its frozen physical drawings")
        unique_ids, inv = np.unique(ids, return_inverse=True)
        keys = store.metric_keys(unique_ids, grant()).astype(str)[inv]
        candidates = candidates.with_columns(pl.Series("key", keys))
    if candidates.height != n_candidates or not candidates.height or candidates["key"].null_count() or (candidates["key"] == "").any():
        raise ValueError(f"{panel} comparison lacks DB exact keys")
    cut = (candidates.join(meta.select("qid", "truth_key"), on="qid", validate="m:1")
           .filter(pl.col("key") != pl.col("truth_key")))
    # A truncated prefix must retain >=25 distinct rivals; lower DB
    # entries can then matter only at tied scores, which rank('min') kept.
    counts = cut.group_by("qid").agg(unique=pl.col("key").n_unique())
    possible = candidates.group_by("qid").len(name="n")
    if (possible.join(counts, on="qid", how="left").filter(
        (pl.col("n") >= DB_PREFIX) & (pl.col("unique").fill_null(0) < 25)
    ).height):
        raise ValueError(f"{panel} DB prefix cannot certify exact top-25 coverage")
    return cut.group_by("qid", "key").agg(pl.col("writer").max())


def slot_scores(t: pl.DataFrame, score: str) -> np.ndarray:
    """Permute finite writer slots within a query; keep unsupported slots fixed."""
    slot = t["writer"].to_numpy()
    values = t[score].cast(pl.Float64).to_numpy()
    ix = np.flatnonzero(np.isfinite(values) & np.isfinite(slot))
    sorted_ix = ix[np.argsort(-values[ix], kind="stable")]
    alt = slot.copy()
    alt[sorted_ix] = slot[ix]
    return alt


def get_scores(base: pl.DataFrame, sources: list[Path], pool: Path, inputs: dict):
    cols = []
    for directory in sources:
        spec = directory / "scores.json"
        sealed = json.loads(spec.read_text())
        tag = sealed["config"]["reader"]
        if sealed["inputs"]["pool"] != receipt.file_digest(pool / "pool.json"):
            raise ValueError("reader scored a different frozen pool")
        inputs[f"{tag}_scores"] = spec
        tables = []
        values = list(next(iter(sealed["config"]["panels"].values()))["finite"])
        if not values or set(cols).intersection(values):
            raise ValueError("unexpected frozen reader channels")
        for name, digest in sealed["outputs"].items():
            fname = check(directory / name, digest)
            inputs[f"{tag}_{name}"] = fname
            tables.append(pl.read_parquet(fname).select(*ID, *values))
        output = pl.concat(tables).cast(base.select(ID).schema)
        if output.select(ID).is_duplicated().any() or output.join(base, on=ID, how="anti").height:
            raise ValueError("reader added or repeated a generated candidate")
        base = base.join(output, on=ID, how="left", validate="1:1", maintain_order="left")
        cols.extend(values)
    return base, tuple(cols)


def blend(rows: pl.DataFrame, channels: tuple[str, ...]) -> tuple[pl.DataFrame, tuple[str, ...]]:
    fused = tuple(f"{x}_rrf" for x in channels if x in {"omni", "e2e"})
    for ch in fused:
        raw = ch.removesuffix("_rrf")
        new_rank = pl.col(raw).rank("average", descending=True).over("qid")
        value = 1 / (FUSION_OFFSET + pl.col("writer_rank")) + 1 / (FUSION_OFFSET + new_rank)
        rows = rows.with_columns(value.alias(ch))
    return rows, (*channels, *fused)


def read_panel(data: Path, rows: pl.DataFrame, panel: str, channels: tuple[str, ...], inputs: dict):
    path = data / PORTFOLIO / f"{panel}_meta.parquet"
    meta = (pl.read_parquet(path).select(pl.col("qid").cast(pl.UInt32), "pool", pl.col("key").alias("truth_key"))
            .sort("qid"))
    inputs[f"{panel}_truth"] = path
    scored = rows.join(meta, on="qid", validate="m:1", maintain_order="left")
    t = scored.filter(pl.col("key") == pl.col("truth_key"))
    if t.height != {"np500": 189, "clean_z": 168}[panel]:
        raise ValueError(f"{panel} exact top-48 reach changed")
    db = db_scores(data, panel, meta, t.select("qid"), inputs)
    columns = ["qid", "key", "writer"]
    reports, arrays = {}, {}
    for depth in DEPTHS:
        cut = scored.filter(pl.col("writer_rank") <= depth)
        truth = cut.filter(pl.col("key") == pl.col("truth_key"))
        reach = np.isin(meta["qid"].to_numpy(), truth["qid"].to_numpy())
        cut, arms = blend(cut, channels)
        canonical = rr(pl.concat([db, cut.select(columns)]), meta, "writer")
        standalone = rr(cut, meta, "writer")
        db_only = rr(pl.concat([db, truth.select(columns)]), meta, "writer")
        variants = []
        for frame in cut.partition_by("qid", maintain_order=True):
            oracle = frame.with_columns((pl.col("key") == pl.col("truth_key")).cast(pl.Float64).alias("truth"))
            variants.append(frame.select(*columns).with_columns(
                *(pl.Series(f"slot_{arm}", slot_scores(frame, arm)) for arm in arms),
                pl.Series("slot_oracle", slot_scores(oracle, "truth")),
            ))
        alts = pl.concat(variants)
        report = {"writer": canonical, "db_only_oracle": db_only,
                  "writer_generated": standalone,
                  "perfect_gen_order_union": rr(pl.concat([
                      db, alts.select("qid", "key", writer=pl.col("slot_oracle"))
                  ]), meta, "writer")}
        for arm in arms:
            scored_frame = cut.select("qid", "key", arm)
            report[f"{arm}_generated"] = rr(scored_frame, meta, arm)
            report[arm] = rr(pl.concat([
                db, alts.select("qid", "key", writer=pl.col(f"slot_{arm}"))
            ]), meta, "writer")
        scopes = {"all": np.ones(meta.height, dtype=bool)}
        if panel == "clean_z":
            scopes.update({name: (meta["pool"] == name).to_numpy() for name in ("z_np", "z_other")})
        reports[str(depth)] = {
            name: {"queries": int(keep.sum()), "reached": int((keep & reach).sum()),
                   "db_only_truth_beats_all": int(np.count_nonzero(keep & (db_only == 1.))),
                   "mrr": {x: float(v[keep].mean()) for x, v in report.items()},
                   "delta_union": {x: paired((report[x] - canonical)[keep], meta["qid"].to_numpy()[keep])
                                   for x in arms}}
            for name, keep in scopes.items()
        }
        arrays.update({f"{col}_at{depth}": val for col, val in report.items()})
    per = meta.select("qid", "pool").with_columns(pl.lit(panel).alias("panel"), *(pl.Series(name, vals) for name, vals in arrays.items()))
    return reports, per


def run(data: Path, pool: Path, score_dirs: list[Path], out: Path):
    meta_path = pool / "pool.json"
    stamp = json.loads(meta_path.read_text())
    inputs = {"pool": meta_path, "pool_rows": check(pool / "pool.parquet", stamp["outputs"]["pool.parquet"])}
    with usage.Scope() as scope:
        base = pl.read_parquet(inputs["pool_rows"])
        rows, channels = get_scores(base, score_dirs, pool, inputs)
        reports, arrays = {}, []
        for panel in ("np500", "clean_z"):
            selected = rows.filter(pl.col("panel") == panel).sort("qid", "writer_rank")
            reports[panel], per = read_panel(data, selected, panel, channels, inputs)
            arrays.append(per)
        w1_rows, w1_channels = blend(rows.filter(panel="w1"), channels)
        reports["w1"], w1_rr = w1.replay(data, w1_rows.select(*w1.ID, *w1_channels), w1_channels)
        out.mkdir(parents=True, exist_ok=False)
        pl.concat(arrays, how="diagonal").write_parquet(out / "np500-clean_z-query.parquet")
        w1_rr.write_parquet(out / "w1-query.parquet")
        final = receipt.receipt(inputs, {"format": "frozen-c3-report-v1", "usage": scope.report()})
        final["results"] = reports
        final["outputs"] = {p.name: receipt.file_digest(p) for p in out.glob("*.parquet")}
    receipt.write(out / "report.json", final)
    for p in ("np500", "clean_z"):
        print(p, json.dumps(reports[p]["48"]["all"]), flush=True)
    print("w1", json.dumps(reports["w1"]["control"]), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--scores", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.data, args.pool, args.scores, args.out)


if __name__ == "__main__":
    main()
