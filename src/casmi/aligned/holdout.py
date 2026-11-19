"""The writer's standing hold-outs: structures no path the writer trains on may see, and its read on them.

    python -m casmi.aligned.holdout build [--column hold_z] [--out data/aligned/holdouts/novel_z.parquet]  # CPU, once
    python -m casmi.aligned.holdout read RUN [CONTROL ...] [--holdout FILE]  # CPU: reach and bucket tables, paired

A hold-out is one parquet file (`HOLDOUTS`, registered in docs/data.md). Each row is a 14-letter key of one kind:
  structure      a held-out structure by its metric key, with its corpus `mol_id`, `cell` ("z": no database or
                 training structure carries one of its half-cores; "z_mate": another structure of the population
                 does, held so that no series member of a "z" structure trains), `np_like` (RDKit NP-likeness > 0),
                 `lib`, and `absent` (the isomer store holds no identity of it: what the read population needs)
  prior_variant  the InChIKey14 of a usable prior row (`data/denovo/corpus`) whose metric key is a held-out
                 structure's but whose InChIKey14 is not (the prior keys rows by InChIKey14: a tautomer or drawing
                 its keys miss; `casmi.aligned.pack.held_out_rows`)
  synth_near     the InChIKey14 of a usable prior row within Morgan r2/2048 Tanimoto `SYNTH_NEAR` of a held-out
                 structure (`sim`). fwd-v2, which synthesised `data/aligned/synth2`, trained on the held-out
                 structures' measured spectra and transfers most to near structures, so those rows' synthesised
                 spectra are withheld; the structure itself stays a formula-only row (it is a database row; what it
                 carries of the held-out spectra is only in its simulated spectra)

What honours it: `casmi.aligned.pack.WriterPack(path, holdout)`. A held-out structure's spectra lose the training role
(so neither `Batches` nor `Lists` draws them as queries, and `Templates` never lends their peaks to a synthesised
spectrum), its molecule is not `train`, a prior row of a structure or prior_variant key is never drawn (formula-only,
synthesised, a list's truth or rival), and a synth_near row has no synthesised spectra. The prior rows are matched by
the pack's `prior_key.npy` (its InChIKey14 ids; a catalogued truth appended to the prior is keyed by its metric key),
so a pack needs its formula index. The trainer takes it as the recipe's `holdout` and records the file's digest.

The read (`queries`, `read`): a structure with `absent`, a spelling and a pack spectrum is a query of `cls` "R" and
`pool` its cell ("z" split by `np_like` into z_np and z_other, and z_mate): its pack spectra of its most frequent
domain, in pack order, the first `MAX_SPECTRA`. `casmi.aligned.reach --set holdout` writes structures for it under
its formula; `casmi.aligned.score cands|run --lists holdout` scores the truth against every identity the isomer store
holds of its formula (its whole bucket; the truth is inserted, since the store lacks it). `read` joins both per
query for each run and differences runs query by query: a control trained on these structures' spectra (one without
the hold-out) shows what having trained on the very spectra read is worth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads

from casmi import usage
from casmi.aligned.pack import PRIOR, STRUCTURES, key_ids

ROOT = Path(__file__).resolve().parents[3]
HOLDOUTS = ROOT / "data/aligned/holdouts"
NOVEL_Z = HOLDOUTS / "novel_z.parquet"
CELLS = ROOT / "data/tmp/aligned_20261116/agents/novel-eval/cells"  # novel-eval's cell R (`cells.py`, `lookups.py`)
ANCHOR_FP = ROOT / "data/e2s/isomers/anchors/fp.npy"  # Morgan r2/2048 of every corpus molecule, by mol_id
SYNTH_NEAR = 0.6
KINDS = ("structure", "prior_variant", "synth_near")
MAX_SPECTRA = 9  # `WriterConfig.spectra`: a read takes a query's first that many
SCHEMA = {"key": pl.String, "kind": pl.String, "mol_id": pl.Int64, "cell": pl.String, "np_like": pl.Boolean,
          "lib": pl.String, "absent": pl.Boolean, "sim": pl.Float64}


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Holdout:
    """A hold-out file's keys as `casmi.aligned.pack.key_ids`: `structures` (held-out metric keys), `prior` (prior
    rows never drawn: the structures' keys and the prior variants), `synth` (prior rows without synthesised
    spectra: those and the near rows), and the table itself."""

    table: pl.DataFrame
    structures: np.ndarray
    prior: np.ndarray
    synth: np.ndarray
    digest: str

    @classmethod
    def read(cls, path: Path) -> Holdout:
        t = pl.read_parquet(path)
        assert set(t["kind"].unique()) <= set(KINDS), "a hold-out row of an unknown kind"
        ids = {k: key_ids(t.filter(kind=k)["key"]) for k in KINDS}
        structures = ids["structure"]
        prior = np.union1d(structures, ids["prior_variant"])
        return cls(t, structures, prior, np.union1d(prior, ids["synth_near"]), digest(path))


@njit(cache=True)
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, parallel=True)
def nearest_of(rows: np.ndarray, held: np.ndarray, floor: float) -> np.ndarray:
    """Per fingerprint of `rows` (N, W u64), its largest Tanimoto to any of `held` (H, W), or 0 where every one is
    at most `floor` (pairs whose bit counts alone bound it at or below `floor` are not compared)."""
    W = rows.shape[1]
    hb = np.zeros(len(held), np.int64)
    for k in range(len(held)):
        for w in range(W):
            hb[k] += _popcount(held[k, w])
    out = np.zeros(len(rows))
    for i in prange(len(rows)):
        nr = 0
        for w in range(W):
            nr += _popcount(rows[i, w])
        best = floor
        for k in range(len(held)):
            lo, hi = min(nr, hb[k]), max(nr, hb[k])
            if hi == 0 or lo <= best * hi:
                continue
            inter = 0
            for w in range(W):
                inter += _popcount(rows[i, w] & held[k, w])
            union = nr + hb[k] - inter
            if inter > best * union:
                best = inter / union
        out[i] = best if best > floor else 0.0
    return out


def structures_of(column: str) -> pl.DataFrame:
    """The hold-out's structures from novel-eval's cell R: `real_holdout.parquet`'s `column` set with the cell
    flags of `real.parquet` and the corpus's SMILES and formula."""
    hold = pl.read_parquet(CELLS / "real_holdout.parquet").filter(column).select("mol_id", "key")
    real = pl.read_parquet(CELLS / "real.parquet", columns=["mol_id", "key", "cell_z", "z_mate", "np_like", "lib"])
    corpus = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "smiles", "formula"]).with_columns(pl.col("mol_id").cast(pl.UInt32))
    t = hold.join(real, on=["mol_id", "key"], how="left").join(corpus, on=["mol_id", "key"], how="left")
    assert t["smiles"].null_count() == 0 and t["cell_z"].null_count() == 0, "a hold-out structure outside cell R or the corpus"
    return t.with_columns(cell=pl.when("cell_z").then(pl.lit("z")).when("z_mate").then(pl.lit("z_mate")).otherwise(pl.lit("other")))


def build(column: str, out: Path, workers: int) -> None:
    from casmi.aligned.pack import held_out_rows
    from casmi.e2s.isomers import IsomerStore

    start = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - start:6.0f} s] {m}", flush=True)  # noqa: E731
    set_num_threads(workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    pool_usage = usage.Workers()
    with usage.Scope() as scope:
        s = structures_of(column)
        absent = IsomerStore.open(unmasked=True).rows_of(s["smiles"].to_list(), workers) < 0
        s = s.with_columns(absent=pl.Series(absent))
        log(f"{s.height} structures ({s.group_by('cell').len().sort('cell').rows()}); the store holds {int((~absent).sum())}")

        corpus = pl.scan_parquet(PRIOR / "corpus.parquet").with_row_index("row").filter(~pl.col("excluded"))
        prior = corpus.select("row", "ik14", "smiles", "formula").collect()
        variant = held_out_rows(prior, s.select("key", "smiles", "formula"), workers, pool_usage)
        variants = prior.filter(pl.Series(variant)).filter(~pl.col("ik14").is_in(s["key"].implode()))["ik14"].unique()
        log(f"prior rows of a held-out metric key {int(variant.sum())}; under another InChIKey14 {len(variants)}")

        held_fp = np.ascontiguousarray(np.load(ANCHOR_FP, mmap_mode="r")[s["mol_id"].to_numpy().astype(np.int64)], np.uint64)
        fps = np.load(PRIOR / "fps.npy", mmap_mode="r")
        rows = prior["row"].to_numpy().astype(np.int64)
        sim = np.zeros(len(rows))
        for lo in range(0, len(rows), 1 << 20):
            part = rows[lo:lo + (1 << 20)]
            sim[lo:lo + len(part)] = nearest_of(np.ascontiguousarray(fps[part], np.uint64), held_fp, 0.4)
        bands = {t: int((sim > t).sum()) for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
        log(f"usable prior rows above Tanimoto t to a held-out structure: {bands}")
        near = prior.select("ik14", sim=pl.Series(sim)).filter(pl.col("sim") > SYNTH_NEAR).group_by("ik14").agg(pl.col("sim").max())

        table = pl.concat([
            s.select("key", kind=pl.lit("structure"), mol_id=pl.col("mol_id").cast(pl.Int64), cell="cell", np_like="np_like",
                     lib="lib", absent="absent", sim=pl.lit(None, pl.Float64)),
            pl.DataFrame({"key": variants}).select("key", kind=pl.lit("prior_variant")),
            near.select(key="ik14", kind=pl.lit("synth_near"), sim="sim"),
        ], how="diagonal_relaxed").select([pl.col(k).cast(t) for k, t in SCHEMA.items()])
        assert table["key"].str.len_bytes().eq(14).all() and table.filter(kind="structure")["key"].is_unique().all()
        table.write_parquet(out)
    report = {"column": column, "structures": s.height, "cells": dict(s.group_by("cell").len().rows()),
              "np_like": int(s["np_like"].sum()), "absent": int(absent.sum()), "prior_variants": len(variants),
              "prior_rows_of_held_keys": int(variant.sum()), "synth_near": near.height, "synth_near_threshold": SYNTH_NEAR,
              "prior_rows_above": bands, "sha256": digest(out), "seconds": time.monotonic() - start,
              "main": usage.process(), "pool": pool_usage.report(), "scope": scope.report()}
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def queries(pack, holdout: Path) -> pl.DataFrame:
    """The read's queries in `pack.queries`' layout (set, qid = mol_id, mol_id, pool, cls, spectra as pack rows,
    mol), one per absent structure the pack holds with a spelling and a spectrum: its spectra of its most frequent
    domain (ties: the lowest), in pack order, the first `MAX_SPECTRA`; plus `np_like` and `lib`."""
    t = Holdout.read(holdout).table.filter(kind="structure").filter("absent")
    mols = pack.molecules.with_row_index("mol").select(pl.col("mol").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64), "spellings")
    t = t.join(mols, on="mol_id", how="inner").filter(pl.col("spellings") > 0)
    s_mol, s_domain = np.asarray(pack.s_mol), np.asarray(pack.s_domain)
    order = np.argsort(s_mol, kind="stable")
    starts = np.searchsorted(s_mol[order], t["mol"].to_numpy())
    ends = np.searchsorted(s_mol[order], t["mol"].to_numpy(), side="right")
    spectra = []
    for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
        rows = np.sort(order[a:b])
        if len(rows):
            domains, counts = np.unique(s_domain[rows], return_counts=True)
            rows = rows[s_domain[rows] == domains[np.argmax(counts)]]
        spectra.append(rows[:MAX_SPECTRA].tolist())
    pool = pl.when(pl.col("cell") == "z").then(pl.when("np_like").then(pl.lit("z_np")).otherwise(pl.lit("z_other"))).otherwise("cell")
    return (t.with_columns(spectra=pl.Series(spectra, dtype=pl.List(pl.Int64)))
            .filter(pl.col("spectra").list.len() > 0)
            .select(set=pl.lit("holdout"), qid="mol_id", mol_id="mol_id", pool=pool, cls=pl.lit("R"), spectra="spectra",
                    mol="mol", np_like="np_like", lib="lib")
            .sort("qid"))


def bucket_ranks(table: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Per query of a bucket read (`casmi.aligned.score.bucket_table`'s rows and their `writer_canon` scores, row
    for row): the rows (`n`, the truth included), how many score strictly above and level with the truth, the
    canonical reciprocal rank (`casmi.metric.expected_rr`, ties in expectation) and the same among the
    natural-product catalogue's rows (`member`) and the truth."""
    from casmi.metric import expected_rr

    t = table.select("qid", "is_true", "member").with_columns(score=scores["score"])
    truth = t.filter("is_true").group_by("qid").agg(truth=pl.col("score").first())
    t = t.join(truth, on="qid").filter(~pl.col("is_true"))
    above, level = pl.col("score") > pl.col("truth"), pl.col("score") == pl.col("truth")
    per = t.group_by("qid").agg(rivals=pl.len(), better=above.sum(), tied=level.sum(), better_np=(above & pl.col("member")).sum(),
                                tied_np=(level & pl.col("member")).sum(), unscored=pl.col("score").is_null().sum())
    per = truth.join(per, on="qid", how="left").with_columns(pl.col("rivals", "better", "tied", "better_np", "tied_np", "unscored").fill_null(0))
    ok = per["truth"].is_not_null().to_numpy()
    rr = np.where(ok, expected_rr(per["better"].to_numpy(), per["tied"].to_numpy()), 0.0)
    rr_np = np.where(ok, expected_rr(per["better_np"].to_numpy(), per["tied_np"].to_numpy()), 0.0)
    return per.with_columns(bucket_rr=pl.Series(rr), bucket_np_rr=pl.Series(rr_np), bucket_rank=pl.col("better") + 1)


def max_train_tanimoto(pack, holdout: Path, mol_ids: np.ndarray, workers: int = 4) -> np.ndarray:
    """Per corpus molecule of `mol_ids`, its largest Tanimoto to a molecule the writer trains on under the
    hold-out (the pack's `train` molecules that the hold-out leaves)."""
    from casmi.aligned.pack import WriterPack

    set_num_threads(workers)
    held = WriterPack(pack.path, holdout)
    train = held.molecules.filter("train")["mol_id"].to_numpy().astype(np.int64)
    fp = np.load(ANCHOR_FP, mmap_mode="r")
    q = np.ascontiguousarray(fp[np.asarray(mol_ids, np.int64)], np.uint64)
    best = np.zeros(len(q))
    for lo in range(0, len(train), 1 << 18):  # the training molecules a chunk at a time against every query
        sims = nearest_of(q, np.ascontiguousarray(fp[np.sort(train[lo:lo + (1 << 18)])], np.uint64), 0.0)
        best = np.maximum(best, sims)
    return best


def read(runs: list[Path], holdout: Path, out: Path | None) -> None:
    """Each run's reach (`<run>/holdout_reach/rows.parquet`) and bucket read (`<run>/holdout_bucket/`) per query,
    their cells, and every later run's paired difference from the first: reach RR (the written structures' order,
    RR@25), written at all, bucket RR, bucket@1, and RR among the catalogue and the truth. Strata: pool (z_np,
    z_other, z_mate), whether the bucket holds a rival, and the largest Tanimoto to a training molecule under the
    hold-out (`nn_train`; the prior's, `nn_prior`, from novel-eval's cell R)."""
    from casmi.aligned.pack import WriterPack

    pack = WriterPack()
    q = queries(pack, holdout)
    near = pl.read_parquet(CELLS / "real.parquet", columns=["mol_id", "nn_prior"]).select(pl.col("mol_id").cast(pl.Int64), "nn_prior")
    q = q.with_columns(nn_train=pl.Series(max_train_tanimoto(pack, holdout, q["mol_id"].to_numpy()))).join(near, on="mol_id", how="left")
    per = []
    for run in runs:
        reach = pl.read_parquet(run / "holdout_reach/rows.parquet", columns=["qid", "rank", "distinct"])
        b = run / "holdout_bucket"
        bucket = bucket_ranks(pl.read_parquet(b / "table.parquet"), pl.read_parquet(b / "scores/writer_canon.parquet"))
        r = (q.select("qid", "pool", "np_like", "lib", "nn_train", "nn_prior", n_spectra=pl.col("spectra").list.len())
             .join(reach.select(pl.col("qid").cast(pl.Int64), "rank", "distinct"), on="qid", how="left")
             .join(bucket.select(pl.col("qid").cast(pl.Int64), "rivals", "bucket_rr", "bucket_np_rr", "bucket_rank"), on="qid", how="left")
             .with_columns(run=pl.lit(run.name), reach_rr=pl.when(pl.col("rank") <= 25).then(1.0 / pl.col("rank")).otherwise(0.0),
                           written=pl.col("rank").is_not_null(), bucket_top1=pl.col("bucket_rank") == 1,
                           has_rival=pl.col("rivals") > 0))
        assert r["bucket_rr"].null_count() == 0, f"{run}: a query without a bucket read"
        per.append(r)
    rows = pl.concat(per)
    if out:
        rows.write_parquet(out)
    measures = ("reach_rr", "written", "bucket_rr", "bucket_top1", "bucket_np_rr")
    agg = [pl.len().alias("n")] + [pl.col(m).cast(pl.Float64).mean().round(3).alias(m) for m in measures]
    strata = {"pool": ["pool"], "pool x rival": ["pool", "has_rival"],
              "pool x nn_train": ["pool", pl.col("nn_train").cut([0.5, 0.6, 0.7], left_closed=True).alias("nn_train_band")]}
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=220, float_precision=3):
        for name, keys in strata.items():
            print(f"== {name}")
            print(rows.group_by("run", *keys).agg(*agg).sort("run", *[k if isinstance(k, str) else k.meta.output_name() for k in keys]))
        base = per[0]
        for other in per[1:]:
            d = base.select("qid", "pool", "has_rival", *measures).join(other.select("qid", *measures), on="qid", suffix="_b")
            diffs = [(pl.col(m).cast(pl.Float64) - pl.col(f"{m}_b").cast(pl.Float64)).alias(m) for m in measures]
            d = d.select("pool", "has_rival", *diffs)
            se = lambda m: (pl.col(m).std() / pl.len().sqrt()).round(4).alias(f"{m}_se")  # noqa: E731
            print(f"== paired {base['run'][0]} - {other['run'][0]} (per-query mean difference, SE)")
            for keys in (["pool"], ["pool", "has_rival"]):
                print(d.group_by(*keys).agg(pl.len().alias("n"), *[x for m in measures for x in (pl.col(m).mean().round(4), se(m))]).sort(*keys))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("build", "read"))
    ap.add_argument("runs", nargs="*", type=Path, help="read: runs whose holdout_reach/ and holdout_bucket/ are read; the first is A")
    ap.add_argument("--column", default="hold_z", help="build: the set of novel-eval's real_holdout.parquet")
    ap.add_argument("--holdout", "--out", dest="holdout", type=Path, default=NOVEL_Z)
    ap.add_argument("--rows", type=Path, help="read: also write the per-query rows here")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.stage == "build":
        build(args.column, args.holdout, min(args.workers, 4))
    else:
        read(args.runs, args.holdout, args.rows)


if __name__ == "__main__":
    main()
