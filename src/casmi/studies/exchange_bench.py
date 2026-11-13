"""Does the exchange generator reach truths the pool lacks, from seeds a spectrum retrieves?

`casmi.studies.mmp_reach` reaches .45 of natural products reported after 2017 by one substituent exchange, from
any world molecule or from the 20 nearest the truth. A generator has neither: its seeds are what the query's
spectrum retrieves. The benchmark here is the eval's class-3 queries (real spectra, the truth and its
equivalents deleted from the databases), each marked by whether the served pool holds its truth
(`in_pool`: the one-edit generators made it); the queries it does not hold are the ones a new candidate source
is for. `mmp_reach`'s temporal targets have no spectra, so they measure reach only.

Seeds per query, none read from the truth except `oracle`'s:

- `world`: the indexed natural products (`mmp_reach index`) nearest, by Morgan Tanimoto, the query's served top
  candidates (`--refs` of them: `casmi.generate.guided`'s references);
- `pool`: the served ranking's top database candidates themselves (the pool is a mass window: same formula or
  an isobaric one);
- `analog`: the library structures the served analog search finds from the spectrum (`casmi.analogs`, 25 per
  query, of any formula: the exchange then changes the formula by the difference);
- `oracle`: the indexed natural products nearest the truth, `mmp_reach`'s `near`.

No seed has the truth's `metric_key` or the InChIKey block of one of its enumerated tautomers (`mmp_reach`'s
guard), and a pool row labelled true is neither a seed nor a reference. Reach is read backwards, per seed: the
seed has a core of one of the truth's cuts as a string (`form`), or a core of the same formula and element
graph that makes the truth's key with the truth's substituent on it (`key`). Both are products
`casmi.generate.exchange` makes from that seed, which `check` confirms by running it. `bound` is the reach from
any indexed natural product (`mmp_reach.one_exchange`: same form only). `pool+analog` and `pool+world` take
their sources' seeds in turn, a structure once, so a number of seeds is the same total for every source. Vocabulary counts leave the truth's
own molecules out (`mmp_reach.own_counts`). Products are counted as (core, substituent) pairs, which bound the
distinct structures from above; `check` gives the candidates.

    python -m casmi.studies.exchange_bench benchmark --out OUT   # written once
    python -m casmi.studies.exchange_bench seeds --out OUT
    python -m casmi.studies.exchange_bench bound --out OUT
    python -m casmi.studies.exchange_bench reach --out OUT       # resumes from OUT/reach shards
    python -m casmi.studies.exchange_bench check --out OUT       # the generator itself on a sample
    python -m casmi.studies.exchange_bench tables --out OUT      # candidate lists for a scorer
    python -m casmi.studies.exchange_bench ranked --out OUT --table T --scores S   # the truth's place in them
    python -m casmi.studies.exchange_bench report --out OUT
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import metric_key, morgan_fingerprints, tanimoto
from casmi.data.library import reference_structures
from casmi.generate import exchange
from casmi.generate.exchange import load_vocabulary, normal, seed_cuts
from casmi.metric import MAX_RANK
from casmi.studies.mmp_reach import (
    HYDROGEN,
    _markdown,
    _missing,
    _tautomers,
    _write,
    couple,
    cut_tables,
    emitted,
    graph,
    one_exchange,
    own_counts,
    world_tables,
)
from casmi.studies.stage_diagnostic import positions

ROOT = Path(__file__).resolve().parents[3]
QUERIES = ROOT / "data/splits/queries.parquet"
POOL = ROOT / "data/eval_v2g/pool.parquet"
RANKED = ROOT / "data/eval_v2g/ranked_v3frag_g_s2.parquet"  # the served (W1) ranking of POOL
WORLD = ROOT / "data/tmp/mmp_20261109"  # `mmp_reach`'s index and vocabulary
SCORE = "rank_score"
ANALOGS = ROOT / "data/eval/analogs.parquet"  # the served analog search's rows: (qid, mol_id, sim)
SOURCES = ("pool", "analog", "world", "oracle")
COMBINED = ("pool+analog", "pool+world")
SEEDS = (5, 20, 50, 200)
DATABASE = pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus", "in_library")
UNCUT = {"qid": pl.UInt32, "source": pl.String, "rank": pl.UInt32, "seed_smiles": pl.String, "why": pl.String}
REACH = {"qid": pl.UInt32, "source": pl.String, "rank": pl.UInt32, "form_cores": pl.Int64, "cores": pl.Int64,
         "kept_cores": pl.Int64, "pairs": pl.UInt32, "pairs_1": pl.UInt32, "pairs_3": pl.UInt32}


# ------------------------------------------------------------------------------------------------ benchmark
def served_top(qids: pl.Series, k: int, database: bool = False) -> pl.DataFrame:
    """The served ranking's top `k` rows per query that are not labelled true (with `database`: nor generated),
    with the pool's columns."""
    wanted = pl.col("qid").is_in(qids.implode())
    rows = pl.scan_parquet(POOL).filter(wanted).select("qid", "ik14", "smiles", "formula", database=DATABASE)
    scores = pl.scan_parquet(RANKED).filter(wanted & ~pl.col("is_true")).select("qid", "ik14", SCORE)
    top = (rows.filter("database") if database else rows).join(scores, on=["qid", "ik14"]).collect(engine="streaming")
    return (top.sort("qid", SCORE, "ik14", descending=[False, True, False])
            .with_columns(rank=pl.int_range(pl.len()).over("qid").cast(pl.UInt32)).filter(pl.col("rank") < k))


def benchmark(args: argparse.Namespace) -> None:
    path = args.out / "benchmark.parquet"
    if path.exists():
        raise SystemExit(f"{path} exists: the benchmark is written once")
    queries = pl.read_parquet(QUERIES).with_row_index("qid").filter(pl.col("cls") == "C3")
    held = pl.scan_parquet(POOL).filter("is_true").select("qid").unique().collect()
    mols, cuts = cut_tables(queries.select(id="qid", smiles="smiles"), args.workers)
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        forms = [r for part in pool.imap_unordered(_tautomers, queries.select("qid", "smiles").iter_rows(), chunksize=8)
                 for r in part]
    forms = pl.DataFrame(forms, schema={"qid": pl.UInt32, "ik14": pl.String}, orient="row").group_by("qid").agg(forms="ik14")
    # The formulas the served ranking would assign: those of its best rows, in order of their first row.
    served = (served_top(queries["qid"], 500).with_columns(pl.col("formula").map_elements(normal, return_dtype=pl.String))
              .unique(["qid", "formula"], keep="first", maintain_order=True).group_by("qid", maintain_order=True)
              .agg(served_formulas=pl.col("formula").head(3)))
    out = (queries.select("qid", "pool", "cls", "smiles", "spectra", split_key="key")
           .join(mols.select(qid="id", canonical="canonical", key="key", formula="formula", heavy="heavy"), on="qid")
           .join(forms, on="qid", how="left").join(served, on="qid", how="left")
           .with_columns(in_pool=pl.col("qid").is_in(held["qid"].implode())).sort("qid"))
    assert (out["key"] == out["split_key"]).all(), "a truth's key is not the split's"
    out = out.drop("split_key")
    args.out.mkdir(parents=True, exist_ok=True)
    _write(cuts.rename({"id": "qid"}), args.out / "truth_cuts.parquet")
    _write(out, path)
    print(f"class-3 queries {queries.height}, standardised {out.height}")
    print(out.group_by("pool").agg(queries=pl.len(), absent=(~pl.col("in_pool")).sum(),
                                   spectra=pl.col("spectra").list.len().sum(),
                                   absent_spectra=pl.col("spectra").list.len().filter(~pl.col("in_pool")).sum()).sort("pool"))


# ------------------------------------------------------------------------------------------------ seeds
def nearest(fp: np.ndarray, refs: np.ndarray, allowed: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(rows, similarity) of the `k` allowed rows of `fp` most similar to any of `refs`, best first."""
    if not len(refs):
        return np.empty(0, np.int64), np.empty(0, np.float32)
    sim = np.zeros(len(fp), np.float32)
    for ref in refs:  # one at a time: the (rows, references, words) intermediate of all at once is the cost
        np.maximum(sim, tanimoto(fp, ref[None])[:, 0], out=sim)
    sim = np.where(allowed, sim, -1.0)
    top = np.argpartition(-sim, k)[:k]
    top = top[np.argsort(-sim[top], kind="stable")]
    return top[sim[top] >= 0], sim[top][sim[top] >= 0]


SEED_ROWS = {"qid": pl.UInt32, "source": pl.String, "rank": pl.UInt32, "seed_ik14": pl.String,
             "seed_smiles": pl.String, "sim": pl.Float32}


def world_seeds(bench: pl.DataFrame, k: int, refs: int, workers: int) -> pl.DataFrame:
    """`world` and `oracle` seeds: the indexed natural products nearest the served top `refs` rows, and the truth."""
    world = world_tables(WORLD)[0].select("ik14", "smiles", "key").collect()
    fp = morgan_fingerprints(world["smiles"].to_list(), workers)
    keys, blocks, smiles = world["key"].to_numpy(), world["ik14"].to_numpy(), world["smiles"].to_list()
    top = served_top(bench["qid"], refs)
    ref_fp, ref_q = morgan_fingerprints(top["smiles"].to_list(), workers), top["qid"].to_numpy()
    truth_fp = morgan_fingerprints(bench["smiles"].to_list(), workers)
    rows = []
    for n, (qid, key, forms) in enumerate(bench.select("qid", "key", "forms").iter_rows()):
        allowed = (keys != key) & ~np.isin(blocks, forms or [])
        for source, target in (("world", ref_fp[ref_q == qid]), ("oracle", truth_fp[n : n + 1])):
            at, sim = nearest(fp, target, allowed, k)
            rows.extend((qid, source, r, blocks[i], smiles[i], float(s))
                        for r, (i, s) in enumerate(zip(at, sim, strict=True)))
    return pl.DataFrame(rows, schema=SEED_ROWS, orient="row")


def pool_seeds(bench: pl.DataFrame, k: int) -> pl.DataFrame:
    """`pool` seeds: the served ranking's top `k` database rows that are no enumerated tautomer of the truth (a
    row with the truth's key is labelled true, and `served_top` has none)."""
    top = served_top(bench["qid"], k + bench["forms"].list.len().max(), database=True)
    return (top.join(bench.select("qid", "forms"), on="qid").filter(~pl.col("ik14").is_in(pl.col("forms").fill_null([])))
            .sort("qid", "rank").with_columns(rank=pl.int_range(pl.len()).over("qid").cast(pl.UInt32))
            .filter(pl.col("rank") < k)
            .select("qid", pl.lit("pool").alias("source"), "rank", seed_ik14="ik14", seed_smiles="smiles",
                    sim=pl.col(SCORE).cast(pl.Float32)))


def analog_seeds(bench: pl.DataFrame) -> pl.DataFrame:
    """`analog` seeds: the analog search's library structures, best first, without those of the truth's key or
    of one of its enumerated tautomers (the search itself leaves a class-2 or 3 query's own structure out)."""
    found = (pl.read_parquet(ANALOGS).join(bench.select("qid", "key", "forms"), on="qid")
             .join(reference_structures(["mol_id", "key", "smiles"]).rename({"key": "seed_key"}).cast({"mol_id": pl.Int64}), on="mol_id"))
    blocks = found.select("smiles").unique().with_columns(ik14=pl.col("smiles").map_elements(exchange.ik14, return_dtype=pl.String))
    return (found.join(blocks, on="smiles").filter((pl.col("seed_key") != pl.col("key")) & pl.col("ik14").is_not_null()
                                                 & ~pl.col("ik14").is_in(pl.col("forms").fill_null([])))
            .sort("qid", "sim", "mol_id", descending=[False, True, False])
            .unique(["qid", "ik14"], keep="first", maintain_order=True)
            .select("qid", pl.lit("analog").alias("source"), rank=pl.int_range(pl.len()).over("qid").cast(pl.UInt32),
                    seed_ik14="ik14", seed_smiles="smiles", sim="sim"))


def seeds(args: argparse.Namespace) -> None:
    """OUT/seeds/{world,pool,analog}.parquet (`world` holds `oracle` too), each written once."""
    bench = pl.read_parquet(args.out / "benchmark.parquet")
    assert bench["forms"].null_count() == 0, "a truth without enumerated tautomers has no tautomer guard"
    made = {"world": lambda: world_seeds(bench, args.k, args.refs, args.workers), "pool": lambda: pool_seeds(bench, args.k),
            "analog": lambda: analog_seeds(bench)}
    for name, make in made.items():
        path = args.out / "seeds" / f"{name}.parquet"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            _write(make().sort("qid", "source", "rank"), path)
    out = read_seeds(args.out)
    per = out.group_by("source", "qid").agg(seeds=pl.len(), sim=pl.col("sim").mean())
    print(per.group_by("source").agg(queries=pl.len(), seeds=pl.col("seeds").sum(), fewest=pl.col("seeds").min(),
                                     sim=pl.col("sim").mean()).sort("source"))


def chosen_seeds(planted: pl.DataFrame, source: str, n: int) -> pl.DataFrame:
    """The first `n` seeds per query of `source`; `a+b` takes the seeds of `a` and `b` in turn, a structure once."""
    parts = source.split("+")
    turn = len(parts) * pl.col("rank") + pl.col("source").replace_strict(parts, range(len(parts)), return_dtype=pl.UInt32)
    return (planted.filter(pl.col("source").is_in(parts)).with_columns(turn=turn).sort("qid", "turn")
            .unique(["qid", "seed_ik14"], keep="first", maintain_order=True)
            .with_columns(rank=pl.int_range(pl.len()).over("qid").cast(pl.UInt32), source=pl.lit(source))
            .filter(pl.col("rank") < n).drop("turn"))


def read_seeds(out: Path) -> pl.DataFrame:
    """Every source's seeds, the combined ones too."""
    planted = pl.read_parquet(out / "seeds/*.parquet")
    return pl.concat([planted, *(chosen_seeds(planted, source, max(SEEDS)) for source in COMBINED)])


# ------------------------------------------------------------------------------------------------ reach
def truth_cuts(args: argparse.Namespace) -> pl.DataFrame:
    """The truths' cuts a product can be: the core at least half of the truth, with `cores`, the vocabulary count
    of the substituent in a world without the truth's own molecules."""
    bench = pl.read_parquet(args.out / "benchmark.parquet")
    cuts = pl.read_parquet(args.out / "truth_cuts.parquet").rename({"qid": "id"})
    vocab = pl.read_parquet(WORLD / "vocabulary.parquet")
    counted = own_counts(bench.select(id="qid", key="key"), cuts, vocab, WORLD)
    return counted.filter(pl.col("n_core") >= pl.col("n_sub")).rename({"id": "qid"})


def bound(args: argparse.Namespace) -> None:
    """Per truth, the best vocabulary count of a one-exchange match with any indexed natural product (0: none)."""
    bench = pl.read_parquet(args.out / "benchmark.parquet")
    cuts = truth_cuts(args)
    _write(cuts, args.out / "truth_counts.parquet")
    sample = bench.select(id="qid", key="key")
    found = one_exchange(sample, cuts.rename({"qid": "id"}), WORLD).filter(pl.col("kind") != "moved")
    blocks = world_tables(WORLD)[0].select(seed="id", seed_ik14="ik14").collect()
    found = (found.join(blocks, on="seed").join(bench.select(id="qid", forms="forms"), on="id")
             .filter(~pl.col("seed_ik14").is_in(pl.col("forms").fill_null([]))))
    per = found.group_by(qid="id").agg(bound_cores=pl.col("cores").max(),
                                       bound_kept=pl.col("cores").filter(pl.col("kind") != "removed").max())
    _write(bench.select("qid").join(per, on="qid", how="left").fill_null(0), args.out / "bound.parquet")


def matches(seed: tuple[exchange.SeedCut, ...], by_core: dict[str, list[tuple[str, int]]],
            by_formula: dict[str, list[tuple[str, str, str, int]]], key: str) -> list[tuple[bool, bool, int]]:
    """(same form, the truth has H there, vocabulary count) of each way one exchange on the seed's cuts gives the
    truth; the generator makes it when the count is in its vocabulary. `by_core` has the truth's (substituent, count) per core; `by_formula` its (graph, core, substituent,
    count) per core formula, for the seed cores that are the truth's in another tautomer."""
    out = []
    for core, sub, _, formula in seed:
        out.extend((True, wanted == HYDROGEN, count) for wanted, count in by_core.get(core, ()) if wanted != sub)
        others = [c for c in by_formula.get(formula, ()) if c[1] != core and c[2] != sub] if core not in by_core else []
        if others:
            own = graph(core)
            for _, _, wanted, count in (c for c in others if c[0] == own):
                product = couple(core, (wanted,))
                if product is not None and metric_key(product) == key:
                    out.append((False, wanted == HYDROGEN, count))
    return out


def _reach(task: tuple) -> tuple[list[tuple], list[tuple]]:
    """REACH rows of one query, and its seeds that cannot be cut (qid, source, rank, SMILES, why): per source and seed rank, the best vocabulary count with which that seed gives the
    truth as the same string (`form_cores`), either way (`cores`) and without the truth being the seed less a
    group (`kept_cores`), 0 for none; and the distinct (core, substituent) pairs of the seeds up to it, for the
    truth's formula, the served first formula and the served first three."""
    qid, key, formula, served, cuts, seeds_ = task
    by_core, by_formula = {}, {}
    for core, sub, core_formula, core_graph, count in cuts:
        if count > 0:
            by_core.setdefault(core, []).append((sub, count))
            by_formula.setdefault(core_formula, []).append((core_graph, core, sub, count))
    formulas = list(dict.fromkeys([formula, *served]))
    rows, skipped = [], []
    for source in (*SOURCES, *COMBINED):
        seen = {f: set() for f in formulas}
        for rank, smiles in sorted((r, s) for src, r, s in seeds_ if src == source):
            seed = seed_cuts(smiles)
            if (why := exchange.uncut(smiles)) is not None:
                skipped.append((qid, source, rank, smiles, why))
            found = matches(seed, by_core, by_formula, key)
            for f in formulas:
                seen[f].update(emitted(seed, exchange._VOCAB, f))
            best = [max((count for form, removed, count in found if keep(form, removed)), default=0)
                    for keep in (lambda form, _: form, lambda *_: True, lambda _, removed: not removed)]
            rows.append((qid, source, rank, *best, len(seen[formula]),
                         len(seen[served[0]]) if served else 0, sum(len(seen[f]) for f in dict.fromkeys(served))))
    return rows, skipped


def reach(args: argparse.Namespace) -> None:
    started = time.monotonic()
    bench = pl.read_parquet(args.out / "benchmark.parquet")
    counts = pl.read_parquet(args.out / "truth_counts.parquet")
    cores = counts.select("core").unique()
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        cores = cores.with_columns(graph=pl.Series(pool.map(graph, cores["core"], chunksize=256), dtype=pl.String))
    counts = counts.join(cores, on="core").group_by("qid").agg(cuts=pl.struct("core", "sub", "core_formula", "graph", "cores"))
    planted = read_seeds(args.out).group_by("qid").agg(seeds=pl.struct("source", "rank", "seed_smiles"))
    tasks = (bench.select("qid", "key", "formula", pl.col("served_formulas").fill_null([]))
             .join(counts, on="qid", how="left").join(planted, on="qid", how="left"))
    vocab = load_vocabulary(WORLD / "vocabulary.parquet", args.min_cores)
    # The pairs are of this vocabulary: a threshold has its own shards.
    for shard, path in _missing(args.out / f"reach-{args.min_cores}", "reach", args.shards, started, args.minutes):
        part = tasks.filter(pl.col("qid") % args.shards == shard)
        work = [(qid, key, formula, served, [tuple(c.values()) for c in cuts or ()],
                 [tuple(s.values()) for s in planted_ or ()])
                for qid, key, formula, served, cuts, planted_ in part.iter_rows()]
        with mp.get_context("forkserver").Pool(args.workers, exchange._use, (vocab,)) as pool:
            done = list(pool.imap_unordered(_reach, work, chunksize=1))
        rows, skipped = ([r for both in done for r in both[i]] for i in range(2))
        _write(pl.DataFrame(skipped, schema=UNCUT, orient="row").sort("qid", "source", "rank"), path.with_name(f"uncut-{shard:03d}.parquet"))
        _write(pl.DataFrame(rows, schema=REACH, orient="row").sort("qid", "source", "rank"), path)
        print(f"shard {shard}: {part.height} queries, {len(rows)} seeds, {len(skipped)} of them not cut, "
              f"{time.monotonic() - started:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ check
def check(args: argparse.Namespace) -> None:
    """Runs the generator on `--n` queries per cell and seed source and compares it with `reach`: the truth is
    among its candidates, by `metric_key`, for the queries `reach` says are reached. It can make a few more: a
    truth that takes another substituent string in the seed's tautomer, or a substituent the vocabulary has only
    with the truth's own molecules, which `reach` leaves out."""
    started = time.monotonic()
    bench = pl.read_parquet(args.out / "benchmark.parquet")
    picked = bench.filter(pl.int_range(pl.len()).shuffle(seed=0).over("pool") < args.n).select("qid", "key", "formula")
    planted = read_seeds(args.out).join(picked.select("qid"), on="qid")
    vocab = load_vocabulary(WORLD / "vocabulary.parquet", args.min_cores)
    said = (pl.read_parquet(args.out / f"reach-{args.min_cores}/reach-*.parquet").filter(pl.col("rank") < args.n_seeds)
            .group_by("qid", "source").agg(said=pl.col("cores").max() >= args.min_cores, pairs=pl.col("pairs").max()))
    rows = []
    for source in ("pool", "analog", "pool+analog"):
        chosen = planted.filter((pl.col("source") == source) & (pl.col("rank") < args.n_seeds))
        t0 = time.monotonic()
        made = exchange.candidates(chosen, picked.select("qid", "formula"), vocab, args.workers)
        seconds = time.monotonic() - t0
        with mp.get_context("forkserver").Pool(args.workers) as pool:  # not the shared key cache: it locks while it computes
            made = made.with_columns(made_key=pl.Series(pool.map(metric_key, made["smiles"], chunksize=64), dtype=pl.String))
        made = made.join(picked.select("qid", "key"), on="qid")
        hit = made.filter(pl.col("made_key") == pl.col("key")).select("qid").unique().with_columns(made=pl.lit(True))
        distinct = made.group_by("qid").agg(candidates=pl.len(), keys=pl.col("made_key").n_unique())
        rows.append(picked.select("qid").join(said.filter(pl.col("source") == source).drop("source"), on="qid", how="left")
                    .join(hit, on="qid", how="left").join(distinct, on="qid", how="left")
                    .with_columns(pl.col("said", "made").fill_null(False), source=pl.lit(source),
                                  per_second=made.height / seconds))
    out = pl.concat(rows)
    _write(out, args.out / "check.parquet")
    print(agreement(out))
    print(f"{time.monotonic() - started:.0f} s on {args.workers} workers")


def agreement(checked: pl.DataFrame) -> pl.DataFrame:
    """Per seed source: the queries `reach` says are reached, those the generator reaches, and each without the
    other; the median pairs, candidates and distinct keys, and the generator's candidates per second."""
    return checked.group_by("source").agg(
        queries=pl.len(), said=pl.col("said").sum(), made=pl.col("made").sum(),
        said_only=(pl.col("said") & ~pl.col("made")).sum(), made_only=(~pl.col("said") & pl.col("made")).sum(),
        pairs=pl.col("pairs").median(), candidates=pl.col("candidates").median(), keys=pl.col("keys").median(),
        candidates_per_second=pl.col("per_second").first()).sort("source")


# ------------------------------------------------------------------------------------------------ end to end
def pool_rows(formulas: pl.DataFrame) -> pl.DataFrame:
    """The pool's rows of the queries' `formulas` (qid, formula), with the pool's truth label."""
    rows = pl.scan_parquet(POOL).filter(pl.col("qid").is_in(formulas["qid"].unique().implode()))
    written = rows.select("formula").unique().collect()
    written = written.with_columns(normal=pl.col("formula").map_elements(normal, return_dtype=pl.String))
    wanted = formulas.join(written, left_on="formula", right_on="normal").select("qid", formula="formula_right", normal="formula")
    return (rows.select("qid", "ik14", "smiles", "formula", "is_true").join(wanted.lazy(), on=["qid", "formula"])
            .select("qid", "ik14", "smiles", formula="normal", source=pl.lit("pool"), is_true="is_true").collect(engine="streaming"))


def _is_truth(task: tuple[str, str, str]) -> bool:
    smiles, truth_graph, key = task
    return graph(smiles) == truth_graph and metric_key(smiles) == key


def tables(args: argparse.Namespace) -> None:
    """OUT/tables/NAME.parquet, the list `casmi.e2s.score --table` and `casmi.forward.score --candidates` read
    (qid, ik14, smiles, formula, source, is_true and the generator's provenance): per query, the pool's rows of
    its formula and the generator's candidates the pool lacks. `--formula truth` is the truth's formula, `served`
    the served ranking's first; the label of a generated row is its `metric_key` being the truth's."""
    started = time.monotonic()
    name = f"{args.source}-{args.n_seeds}-{args.formula}-{args.budget}"
    bench = pl.read_parquet(args.out / "benchmark.parquet")
    wanted = (bench.select("qid", "formula") if args.formula == "truth" else
              bench.select("qid", formula=pl.col("served_formulas").list.first()).drop_nulls())
    seeds_ = read_seeds(args.out).filter((pl.col("source") == args.source) & (pl.col("rank") < args.n_seeds))
    vocab = load_vocabulary(WORLD / "vocabulary.parquet", args.min_cores)
    t0 = time.monotonic()
    made = exchange.candidates(seeds_, wanted, vocab, args.workers, args.budget)
    seconds = time.monotonic() - t0
    held = pool_rows(wanted)
    truths = bench.select("qid", "key", graph=pl.col("canonical").map_elements(graph, return_dtype=pl.String))
    new = made.join(held.select("qid", "ik14"), on=["qid", "ik14"], how="anti").join(truths, on="qid")
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        labels = pool.map(_is_truth, zip(new["smiles"], new["graph"], new["key"], strict=True), chunksize=512)
    new = new.with_columns(is_true=pl.Series(labels, dtype=pl.Boolean)).drop("graph", "key")
    out = pl.concat([held, new], how="diagonal").sort("qid", "source", "seed_rank", "ik14")
    _write(out, args.out / "tables" / f"{name}.parquet")
    per = made.group_by("qid").len()["len"]
    print(f"{name}: {made.height} candidates of {per.len()} queries in {seconds:.0f} s on {args.workers} workers "
          f"({made.height / seconds:.0f}/s), per query median {per.median():.0f}, p90 {per.quantile(.9):.0f}, max {per.max()}; "
          f"{new.height} the pool lacks, {new['is_true'].sum()} of them a truth; pool rows {held.height}; "
          f"{time.monotonic() - started:.0f} s", flush=True)


def placing(table: pl.DataFrame, score: str, bench: pl.DataFrame) -> pl.DataFrame:
    """Per benchmark part and cell, for the pool's rows, the generated rows and both: the share of all its
    queries with the truth in the list, in its top 1, 5 and `MAX_RANK` by `score`, and the mean expected
    reciprocal rank (a query without the truth in the list counts 0); `rows` is the median list."""
    lists = {"pool": pl.col("source") == "pool", "generated": pl.col("source") != "pool", "both": pl.lit(True)}
    meta = bench.select("qid", "pool", "in_pool")
    parts = []
    for name, keep in lists.items():
        rows = table.filter(keep)
        sizes = rows.group_by("qid").agg(rows=pl.len())
        parts.append(meta.join(positions(rows, [score]), on="qid", how="left").join(sizes, on="qid", how="left")
                     .with_columns(pl.col("rows").fill_null(0), list=pl.lit(name)))
    per = pl.concat(parts)
    rank = pl.col("rank").fill_null(float("inf"))
    return pl.concat([
        per.filter(keep).group_by("pool", "list", maintain_order=True).agg(
            queries=pl.len(), truth_in_list=pl.col("rank").is_not_null().mean(),
            **{f"top{k}": (rank <= k).mean() for k in (1, 5, MAX_RANK)}, rr=pl.col("rr").fill_null(0).mean(),
            rows=pl.col("rows").median()).with_columns(part=pl.lit(part))
        for part, keep in (("absent", ~pl.col("in_pool")), ("all C3", pl.lit(True)))]).sort("part", "pool").select(
        "part", "pool", "list", pl.exclude("part", "pool", "list"))


def ranked(args: argparse.Namespace) -> None:
    """Reads a table with a score of its rows (`--scores`: qid, ik14 and `--score`), written beside the table."""
    table = pl.read_parquet(args.table).join(pl.read_parquet(args.scores).select("qid", "ik14", args.score).unique(["qid", "ik14"]),
                                             on=["qid", "ik14"], how="left")
    bench = pl.read_parquet(args.out / "benchmark.parquet")
    scored = table.group_by("source").agg(rows=pl.len(), scored=pl.col(args.score).is_not_null().mean())
    text = "\n\n".join([f"## {args.table.name} by {args.score}: rows with a score", _markdown(scored.sort("source")),
                         f"## {args.table.name} by {args.score}: the truth's place (RR@{MAX_RANK} expected over ties; every query of the part counts)",
                         _markdown(placing(table, args.score, bench))]) + "\n"
    args.table.with_suffix(f".{args.score}.md").write_text(text)
    print(text)


# ------------------------------------------------------------------------------------------------ report
def curves(reached: pl.DataFrame, bench: pl.DataFrame, min_cores: int) -> pl.DataFrame:
    """Per benchmark part, cell, seed source and number of seeds: the share of queries reached, in each reading,
    the median seeds a query has of that many, and the median pairs made."""
    served = pl.col("served_formulas").fill_null([])
    meta = bench.select("qid", "pool", "in_pool", first=(served.list.first() == pl.col("formula")).fill_null(False),
                        three=served.list.contains(pl.col("formula")))
    flags = {"form": "form_cores", "hit": "cores", "kept": "kept_cores"}
    counts = pl.col("pairs", "pairs_1", "pairs_3")
    parts = []
    for n in SEEDS:
        per = reached.filter(pl.col("rank") < n).group_by("qid", "source").agg(
            *((pl.col(column).max() >= min_cores).alias(flag) for flag, column in flags.items()), counts.max(),
            used=pl.len())
        # A query without a seed of some source is unreached from it, with no pairs.
        every = meta.join(pl.DataFrame({"source": [*SOURCES, *COMBINED]}), how="cross")
        parts.append(every.join(per, on=["qid", "source"], how="left").with_columns(
            pl.col("form", "hit", "kept").fill_null(False), counts.fill_null(0), pl.col("used").fill_null(0),
            seeds=pl.lit(n)))
    per = pl.concat(parts)
    groups = [("absent", ~pl.col("in_pool")), ("all C3", pl.lit(True))]
    return pl.concat([
        per.filter(keep).group_by("pool", "source", "seeds").agg(
            queries=pl.len(), seeds_used=pl.col("used").median(), same_form=pl.col("form").mean(), reach=pl.col("hit").mean(),
            without_removed=pl.col("kept").mean(), first_formula=(pl.col("hit") & pl.col("first")).mean(),
            three_formulas=(pl.col("hit") & pl.col("three")).mean(), pairs=pl.col("pairs").median(),
            pairs_first=pl.col("pairs_1").median(), pairs_three=pl.col("pairs_3").median())
        .with_columns(part=pl.lit(name)) for name, keep in groups]).sort("part", "pool", "source", "seeds")


def report(args: argparse.Namespace) -> None:
    bench = pl.read_parquet(args.out / "benchmark.parquet")
    reached = pl.read_parquet(args.out / f"reach-{args.min_cores}/reach-*.parquet")
    limit = pl.read_parquet(args.out / "bound.parquet").join(bench.select("qid", "pool", "in_pool"), on="qid")
    served = pl.col("served_formulas").fill_null([])
    sizes = bench.group_by("pool").agg(
        queries=pl.len(), absent=(~pl.col("in_pool")).sum(), spectra=pl.col("spectra").list.len().sum(),
        absent_spectra=pl.col("spectra").list.len().filter(~pl.col("in_pool")).sum(),
        first_formula=(served.list.first() == pl.col("formula")).fill_null(False).mean(),
        three_formulas=served.list.contains(pl.col("formula")).mean()).sort("pool")
    bounds = pl.concat([
        limit.filter(keep).group_by("pool").agg(
            queries=pl.len(), any_count=(pl.col("bound_cores") > 0).mean(),
            **{f"count >= {t}": (pl.col("bound_cores") >= t).mean() for t in (args.min_cores, 20, 100)},
            without_removed=(pl.col("bound_kept") >= args.min_cores).mean()).with_columns(part=pl.lit(name))
        for name, keep in (("absent", ~pl.col("in_pool")), ("all C3", pl.lit(True)))]).sort("part", "pool")
    table = curves(reached, bench, args.min_cores)
    skipped = pl.read_parquet(args.out / f"reach-{args.min_cores}/uncut-*.parquet")
    uncut = (reached.group_by("source").agg(seeds=pl.len())
             .join(skipped.group_by("source", "why").agg(not_cut=pl.len(), structures=pl.col("seed_smiles").n_unique(),
                                                         example=pl.col("seed_smiles").first()), on="source").sort("source", "why"))
    parts = ["## Benchmark: class-3 eval queries (first/three: the truth's formula is the served ranking's first, or among its first three)",
             _markdown(sizes),
             "## Reach from any indexed natural product, same form only (no ceiling on the curves below: they count "
             "matches through another tautomer and pool seeds the index lacks)",
             _markdown(bounds.select("part", "pool", pl.exclude("part", "pool"))),
             f"## Reach from retrieved seeds, vocabulary count >= {args.min_cores} (pairs: median (core, substituent) pairs made)",
             _markdown(table.select("part", "pool", "source", "seeds", pl.exclude("part", "pool", "source", "seeds")))]
    parts += ["## Seeds that give no cuts, and so no products (a seed is counted in each query and source that has it)",
              _markdown(uncut)]
    if (args.out / "check.parquet").exists():
        made = pl.read_parquet(args.out / "check.parquet")
        parts += ["## The generator itself on a sample (said: `reach`; made: the truth's key is among its products)",
                  _markdown(agreement(made))]
    text = "\n\n".join(parts) + "\n"
    (args.out / "exchange_bench.md").write_text(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    commands = {f.__name__: sub.add_parser(f.__name__) for f in (benchmark, seeds, bound, reach, check, tables, ranked, report)}
    for p in commands.values():
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--workers", type=int, default=12)
        p.add_argument("--min-cores", type=int, default=exchange.MIN_CORES)
    commands["seeds"].add_argument("--k", type=int, default=max(SEEDS), help="seeds per query and source")
    commands["seeds"].add_argument("--refs", type=int, default=5, help="served top candidates the world seeds are near")
    commands["reach"].add_argument("--shards", type=int, default=16)
    commands["reach"].add_argument("--minutes", type=float, default=50, help="no shard is started after this long")
    commands["check"].add_argument("--n", type=int, default=20, help="queries per cell")
    commands["check"].add_argument("--n-seeds", type=int, default=50)
    commands["tables"].add_argument("--source", choices=(*SOURCES, *COMBINED), default="pool+analog")
    commands["tables"].add_argument("--n-seeds", type=int, default=50)
    commands["tables"].add_argument("--formula", choices=("truth", "served"), default="truth")
    commands["tables"].add_argument("--budget", type=int, default=2000, help="generated candidates per query")
    commands["ranked"].add_argument("--table", type=Path, required=True)
    commands["ranked"].add_argument("--scores", type=Path, required=True)
    commands["ranked"].add_argument("--score", default="fwd_ll")
    args = ap.parse_args()
    globals()[args.cmd](args)
    print(f"peak RSS of the main process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
