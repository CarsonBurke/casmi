"""Same-formula ranking assays for the retrieval-augmented forward model against fwd-v2 on identical rows.

Two populations, both W1's real guided shortlist (`data/eval_v2g/shortlist_v3_frag_nosid_f.parquet`)
restricted to the truth's formula, no truth insertion, W1 row order as the tie-break, metric-key
deduplication (`casmi.forward.ranking.query_ranks`):

  dev     the FCP checkpoint-selection protocol (415 np/pub C2/C3 queries, `data/tmp/fcp/protocol.json`);
          `prepare-dev` re-collates its candidates with references into a manifest the trainer's
          `RankingEvaluator` reads, so selection is on exactly fwd-v2's FCP rows
  report  every other shortlist query: FCP's reserved outer np/pub queries (C1-C3) and all e180 queries,
          never used for selection. The headline is the equal-cell macro over np/pub C2/C3 (FCP's metric);
          The e180 C2/C3 macro is a first-class cell alongside it (the hidden test is largely e180-like
          synthetic truths); C1 is read out separately. Both macros are also split by truth-reference
          similarity bin.

References at scoring time follow one rule (`exclude_listed`): no candidate of a query takes a reference
whose structure is itself a candidate of that query. Leave-self-out keeps a candidate from its own spectra;
without this rule a C1 query's decoys would take the truth's library spectra as their reference.

Every assay scores fwd-v2 and the retrieval-augmented model with the same code, rows and spectra. Controls:
the retrieval model with references withheld (its no-reference path: what retraining and the library alias
add), with references shuffled among candidates of similar reference similarity (`--control shuffled`: what
the spectra add beyond the availability of a close reference), and fwd-v2 plus a reference-similarity prior
fitted on dev (`prior`: what a structure-only proximity prior alone gives). `--control leave-self-out`
scores with the training rule alone (no `exclude_listed`), as a sensitivity readout of that rule.

    uv run python -m casmi.forward.rag_eval build --out DIR                  # CPU: report set and its rows
    uv run python -m casmi.forward.rag_eval prepare-dev --config C --out DIR # CPU: dev manifest
    uv run python -m casmi.forward.rag_eval score --ckpt CK --set S --out F [--no-reference] [--lib-alias] [--control shuffled|leave-self-out]
    uv run python -m casmi.forward.rag_eval collate --config C --set S --out ROOT [--control C] [--shard i --shards N]  # CPU
    uv run python -m casmi.forward.rag_eval arms --ckpt RAG --batches ROOT/... --out DIR [--cleanup]  # GPU, 4 arms
    uv run python -m casmi.forward.rag_eval merge --set S --out F --shards N   # after `score --shard i --shards N`
    uv run python -m casmi.forward.rag_eval prior --scores DEV.parquet REPORT.parquet --out F
    uv run python -m casmi.forward.rag_eval relations --config C --set S --out F   # CPU: candidate-reference relations
    uv run python -m casmi.forward.rag_eval report --scores A.parquet B.parquet ... --out R.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from casmi.chem import metric_key
from casmi.config import parse_config
from casmi.forward.data import item_costs
from casmi.forward.ranking import query_ranks, sha256
from casmi.forward.reference import Neighbours
from casmi.molstore import MolStore
from casmi.spectra import LIB_INDEX, SpectrumStore

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "data/tmp/ragfwd_20261108/eval"
REF = ROOT / "data/tmp/ragfwd_20261108/ref"
FCP = ROOT / "data/tmp/fcp"
SHORTLIST = ROOT / "data/eval_v2g/shortlist_v3_frag_nosid_f.parquet"
CACHE = "cache"  # the shared candidate molecule cache (`casmi.molstore.mol_cache`); rows in `store_row`
SETS = {
    "dev": (FCP / "dev_queries.parquet", FCP / "dev_candidates.parquet", ROOT / "data/molstore/fcp_dev",
            REF / "neighbours_dev.npz"),
    "report": (EVAL / "report_queries.parquet", EVAL / "report_candidates.parquet", CACHE,
               REF / "neighbours_report.npz"),
}
SIM_BINS = (0.0, 0.4, 0.6, 0.8, 1.0001)
HEADLINE_CELLS = ("npC2", "npC3", "pubC2", "pubC3")
E180_CELLS = ("e180C2", "e180C3")  # first-class: the hidden test is largely e180-like synthetic truths


def _metric_keys(smiles: list[str], workers: int) -> list[str | None]:
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) as ex:
        return list(ex.map(metric_key, smiles, chunksize=256))


def open_store(spec: Path | str) -> MolStore:
    if spec == CACHE:
        from casmi.molstore import mol_cache

        return MolStore(mol_cache())
    return MolStore(spec)


def with_store_rows(candidates: pl.DataFrame, spec: Path | str) -> pl.DataFrame:
    """`candidates` with their molecule store rows (`store_row`)."""
    if "store_row" in candidates.columns:
        return candidates
    index = {s: i for i, s in enumerate(pl.read_parquet(Path(spec) / "smiles.parquet")["smiles"].to_list())}
    return candidates.with_columns(store_row=pl.Series([index[s] for s in candidates["smiles"].to_list()],
                                                       dtype=pl.Int64))


def build_report_set(out: Path, workers: int) -> None:
    """Report queries (FCP outer + every e180 query) and their same-formula W1 shortlist rows, featurised into
    the shared candidate cache."""
    from casmi.forward.score import candidate_store

    queries_path, rows_path = out / "report_queries.parquet", out / "report_candidates.parquet"
    if not rows_path.exists():
        queries = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid")
        outer = pl.read_parquet(FCP / "outer_queries.parquet")
        dev = set(pl.read_parquet(FCP / "dev_queries_including_c1.parquet")["qid"].to_list())
        e180 = queries.filter(pl.col("pool") == "e180")
        e180 = e180.with_columns(cell=pl.col("pool") + pl.col("cls"),
                                 metric_key=pl.Series(_metric_keys(e180["smiles"].to_list(), workers), dtype=pl.String))
        report = pl.concat([outer, e180.select(outer.columns).cast(outer.schema)])
        assert not set(report["qid"].to_list()) & dev, "report queries overlap the selection queries"
        rows = (pl.read_parquet(SHORTLIST).with_row_index("w1_row")
                .join(report.select("qid", pl.col("formula").alias("truth_formula")), on="qid")
                .filter(pl.col("formula") == pl.col("truth_formula")).sort("w1_row").drop("truth_formula", "w1_row"))
        smiles = rows["smiles"].unique().to_list()
        keys = dict(zip(smiles, _metric_keys(smiles, workers), strict=True))
        rows = rows.with_columns(pl.col("smiles").replace_strict(keys, return_dtype=pl.String).alias("metric_key"))
        out.mkdir(parents=True, exist_ok=True)
        report.write_parquet(queries_path)
        rows.write_parquet(rows_path)
    rows = pl.read_parquet(rows_path)
    if "store_row" not in rows.columns:
        _, store_rows = candidate_store(rows["smiles"].to_list(), workers)
        rows = rows.with_columns(store_row=pl.Series(np.asarray(store_rows, np.int64)))
        rows.write_parquet(rows_path)
    print(pl.read_parquet(queries_path).group_by("cell").len().sort("cell"), rows.height, flush=True)


def eval_set(name: str):
    queries, candidates, store, neighbours = SETS[name]
    return pl.read_parquet(queries), with_store_rows(pl.read_parquet(candidates), store), store, neighbours


def _items(queries: pl.DataFrame, candidates: pl.DataFrame, store: MolStore):
    """(supported candidate indices, (store row, query spectra) items) of an evaluation set."""
    spectra = dict(queries.select("qid", "spectra").iter_rows())
    rows = candidates["store_row"].to_numpy()
    supported = np.flatnonzero(store.status[rows] != 2)
    qids = candidates["qid"].to_list()
    return supported, [(int(rows[i]), list(spectra[qids[i]])) for i in supported]


def exclude_listed(neighbours: Neighbours, candidates: pl.DataFrame, pool_keys: pl.DataFrame | None = None,
                   chunk: int = 65536) -> Neighbours:
    """`neighbours` without, for each candidate store row, the pool molecules whose structure (metric key) is a
    candidate of any query listing that row; the remaining neighbours keep their order. Needs only the candidate
    lists, so it applies to unlabelled queries alike."""
    if pool_keys is None:  # (mol_id, metric_key) of the corpus structures
        pool_keys = pl.read_parquet(REF / "structure_keys.parquet")
    n, k = neighbours.mol.shape
    listed = candidates.select("qid", "store_row", "metric_key").drop_nulls("metric_key")
    # Dense codes for the listed structures and the listing queries; a pool molecule's code is -1 when no list
    # holds its structure.
    keys = listed.select("metric_key").unique(maintain_order=True).with_row_index("code")
    queries = listed.select("qid").unique(maintain_order=True).with_row_index("q")
    coded = pool_keys.join(keys, on="metric_key").select("mol_id", "code")
    top = max(int(neighbours.mol.max(initial=-1)), int(pool_keys["mol_id"].max() or 0))
    pool_code = np.full(top + 1, -1, np.int32)
    pool_code[coded["mol_id"].to_numpy()] = coded["code"].to_numpy()
    lists = listed.join(keys, on="metric_key").join(queries, on="qid").select("q", "store_row", "code")
    width = np.int64(len(keys))
    pairs = lists.select("q", "code").unique()  # (query, listed structure) as sorted int64 keys
    pair_keys = np.sort(pairs["q"].to_numpy().astype(np.int64) * width + pairs["code"].to_numpy())
    # The queries listing each store row (CSR over the distinct listed store rows).
    by_row = lists.select("store_row", "q").unique().sort("store_row", "q")
    listed_rows, q_start = np.unique(by_row["store_row"].to_numpy(), return_index=True)
    q_end = np.r_[q_start[1:], len(by_row)]
    q_of = by_row["q"].to_numpy().astype(np.int64)
    table_rows = np.arange(n) if neighbours.rows is None else np.asarray(neighbours.rows)
    at = np.minimum(np.searchsorted(listed_rows, table_rows), max(len(listed_rows) - 1, 0))
    known = (listed_rows[at] == table_rows) if len(listed_rows) else np.zeros(n, bool)
    row_start = np.where(known, q_start[at] if len(listed_rows) else 0, 0)
    row_count = np.where(known, (q_end - q_start)[at] if len(listed_rows) else 0, 0)

    mol, sim = np.array(neighbours.mol), np.array(neighbours.sim)
    drop = np.zeros((n, k), bool)
    for a in range(0, n, chunk):  # bounded temporaries: chunk x k entries at a time
        m = mol[a : a + chunk]
        code = np.where(m >= 0, pool_code[np.maximum(m, 0)], -1)
        t, j = np.nonzero((code >= 0) & (row_count[a : a + chunk, None] > 0))
        if not len(t):
            continue
        c = code[t, j].astype(np.int64)
        t += a
        reps = row_count[t]  # one (query, structure) probe per query listing the entry's row
        within = np.arange(int(reps.sum())) - np.repeat(np.cumsum(reps) - reps, reps)
        key = q_of[np.repeat(row_start[t], reps) + within] * width + np.repeat(c, reps)
        hit = pair_keys[np.minimum(np.searchsorted(pair_keys, key), len(pair_keys) - 1)] == key
        drop[np.repeat(t, reps)[hit], np.repeat(j, reps)[hit]] = True
    rows = np.flatnonzero(drop.any(1))
    for a in range(0, len(rows), chunk):  # kept entries first, in order; dropped ones become padding
        r = rows[a : a + chunk]
        d = drop[r]
        order = np.argsort(d, axis=1, kind="stable")
        mol[r] = np.take_along_axis(np.where(d, -1, mol[r]), order, 1)
        sim[r] = np.take_along_axis(np.where(d, 0, sim[r]), order, 1)
    print(f"exclude_listed: {len(rows)} of {n} rows lost {int(drop.sum())} listed neighbours", flush=True)
    return replace(neighbours, mol=mol, sim=sim)


def shuffle_references(neighbours: Neighbours, seed: int = 0, bins: int = 20) -> Neighbours:
    """Control: every row takes the neighbour list of another row whose nearest similarity falls in the same
    quantile bin, so how close a reference is stays as it was and what it measured does not."""
    rng = np.random.default_rng(seed)
    top = neighbours.sim[:, 0]
    edges = np.quantile(top, np.linspace(0, 1, bins + 1)[1:-1])
    group = np.digitize(top, edges)
    perm = np.arange(len(top))
    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        perm[idx] = rng.permutation(idx)
    return replace(neighbours, mol=neighbours.mol[perm], sim=neighbours.sim[perm])


def serving_neighbours(set_name: str, candidates: pl.DataFrame, control: str = "") -> Neighbours:
    neighbours = Neighbours.load(SETS[set_name][3])
    if control != "leave-self-out":  # sensitivity: the training rule alone, decoys may take a listed structure
        neighbours = exclude_listed(neighbours, candidates)
    return shuffle_references(neighbours) if control == "shuffled" else neighbours


def aliased_spectra(lib_alias: dict[str, str]) -> SpectrumStore:
    """The corpus spectrum store with library ids remapped (`casmi.forward.rag.RagSettings.lib_alias`)."""
    spectra = SpectrumStore()
    lib = spectra.lib_id.copy()
    for a, b in lib_alias.items():
        lib[lib == LIB_INDEX[a]] = LIB_INDEX[b]
    spectra.lib_id = lib
    return spectra


def score(ckpt: Path, set_name: str, out: Path, *, no_reference: bool, lib_alias: bool, control: str,
          workers: int, shard: tuple[int, int] = (0, 1)) -> None:
    """Score an evaluation set with a forward checkpoint (CUDA, BF16, compiled and captured). With
    `shard` (i, n), only the queries with qid % n == i, written to `out`'s shard file (`shard_path`); `merge`
    joins the n shards."""
    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward.score import load_model, score_items

    use_expandable_segments()
    start = time.monotonic()
    queries, candidates, store_spec, _ = eval_set(set_name)
    model, cfg = load_model(ckpt, torch.device("cuda"))
    rag = cfg.architecture == "rag"
    # A retrieval model's collator applies its own alias; --lib-alias applies the same map to fwd-v2.
    spectra = aliased_spectra(cfg.rag.lib_alias) if lib_alias and not rag else SpectrumStore()
    store = open_store(store_spec)
    # References are assigned over every list (`exclude_listed` unions a row's lists), then sharded.
    neighbours = serving_neighbours(set_name, candidates, control) if rag and not no_reference else None
    i, n = shard
    mine = np.flatnonzero(candidates["qid"].to_numpy() % n == i)
    subset = candidates[mine]
    supported, items = _items(queries, subset, store)
    print(f"setup {time.monotonic() - start:.0f} s; shard {i}/{n}: {len(items)} candidates", flush=True)
    start = time.monotonic()
    ll, _ = score_items(model, store, spectra, items, cfg, workers=workers, neighbours=neighbours)
    seconds = time.monotonic() - start
    scores = np.full(subset.height, np.nan)
    scores[supported] = ll
    path = shard_path(out, shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    subset.select("qid", "ik14", "metric_key").with_columns(pl.Series("row", mine), pl.Series("fwd_ll", scores)).write_parquet(path)
    meta = {"ckpt": str(ckpt), "set": set_name, "no_reference": no_reference, "lib_alias": lib_alias or rag,
            "control": control, "shard": list(shard), "candidates": subset.height, "scored": len(items),
            "seconds": seconds, "candidates_per_second": len(items) / seconds, "config": asdict(cfg)}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}), flush=True)


ARMS = ("rag", "rag_noref", "v2_alias", "v2")


def collate_dir(root: Path, set_name: str, control: str, shard: tuple[int, int]) -> Path:
    return root / f"{set_name}{'_' + control if control else ''}_shard{shard[0]}of{shard[1]}"


def collate_arms(config: Path, set_name: str, root: Path, *, control: str, workers: int,
                 shard: tuple[int, int] = (0, 1)) -> Path:
    """CPU: collate one shard of an evaluation set with references under `config`'s recipe, once for every
    arm `replay_arms` scores, into compressed batch files (buffer, owner item, spectrum ids). Collation is
    the whole cost of scoring; doing it here keeps the GPU job from waiting on it."""
    from casmi.forward.rag import make_rag_collator
    from casmi.forward.score import PackedItems
    from casmi.forward.train import TrainConfig, fit_batch_shape

    start = time.monotonic()
    cfg = parse_config(TrainConfig(), ["--config", str(config)])
    queries, candidates, store_spec, _ = eval_set(set_name)
    spectra = SpectrumStore()
    store = open_store(store_spec)
    neighbours = serving_neighbours(set_name, candidates, control)  # over every list, then sharded
    i, n = shard
    mine = np.flatnonzero(candidates["qid"].to_numpy() % n == i)
    supported, items = _items(queries, candidates[mine], store)
    R = cfg.spectra_per_mol
    units = [(k, m, specs[j : j + R]) for k, (m, specs) in enumerate(items) for j in range(0, len(specs), R)]
    costs = item_costs(store, np.diff(spectra.peak_off), [(m, sp) for _, m, sp in units], cfg.max_peaks)
    shape = fit_batch_shape(costs, cfg, cfg.pair_budget)
    collator = make_rag_collator(spectra, shape, cfg.rag, neighbours, max_peaks=cfg.max_peaks,
                                 intensity_power=cfg.intensity_power)
    out = collate_dir(root, set_name, control, shard)
    out.mkdir(parents=True, exist_ok=True)
    cursor = np.zeros(len(items), np.int64)  # next spectrum of each item: batches keep unit order
    n_batches = 0
    for b, batch in enumerate(DataLoader(PackedItems(store, collator, units, costs), batch_size=None,
                                         num_workers=workers, prefetch_factor=2)):
        k = batch["n_spectra"]
        owner = batch["owner"].numpy()
        specs = np.empty(k, np.int64)
        for j, o in enumerate(owner):
            specs[j] = items[o][1][cursor[o]]
            cursor[o] += 1
        np.savez_compressed(out / f"{b:06d}.npz", buf=batch["buf"].numpy(), owner=owner, spec=specs)
        n_batches += 1
    assert all(cursor[t] == len(items[t][1]) for t in range(len(items))), "spectra out of order"
    (out / "index.json").write_text(json.dumps({
        "config": str(config), "set": set_name, "control": control, "shard": list(shard), "shape": asdict(shape),
        "batches": n_batches, "n_items": len(items), "rows": mine.tolist(), "supported": supported.tolist(),
        "seconds": time.monotonic() - start, "workers": workers}))
    print(f"collated {len(items)} candidates into {n_batches} batches in {time.monotonic() - start:.0f} s", flush=True)
    return out


@torch.no_grad()
def replay_arms(rag_ckpt: Path, base_ckpt: Path, batches: Path, out_dir: Path, *, cleanup: bool) -> None:
    """GPU: every arm that shares one collation (`collate_arms`), each batch replayed through two captured
    graphs: the retrieval model with its references (`rag`) and withheld (`rag_noref`: every molecule's
    reference dropped, the path no-reference molecules take), and the base model on the aliased library rows
    (`v2_alias`) and on the spectra's own (`v2`). Writes `out_dir/{set}_{arm}{_control}` shard files."""
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
    from casmi.forward.rag import shape_from
    from casmi.forward.score import load_model

    use_expandable_segments()
    index = json.loads((batches / "index.json").read_text())
    device = torch.device("cuda")
    rag, cfg = load_model(rag_ckpt, device)
    base, base_cfg = load_model(base_ckpt, device)
    if cfg.architecture != "rag" or base_cfg.architecture != "graph":
        raise ValueError("replay_arms takes a retrieval-augmented and a plain graph checkpoint")
    collated = parse_config(type(cfg)(), ["--config", index["config"]])
    for name in ("spectra_per_mol", "max_peaks", "intensity_power"):
        if not getattr(cfg, name) == getattr(base_cfg, name) == getattr(collated, name):
            raise ValueError(f"the models and the batches collate differently: {name}")
    if {k: v for k, v in asdict(cfg.rag).items() if k != "ref_dropout"} != \
            {k: v for k, v in asdict(collated.rag).items() if k != "ref_dropout"}:
        raise ValueError("the batches were collated with another reference recipe")
    shape = shape_from(index["shape"])
    forwards = {name: GraphedForward(model, compile_static(model, c.compile_mode), StaticBatch(shape, device),
                                     torch.bfloat16) for name, model, c in (("rag", rag, cfg), ("v2", base, base_cfg))}
    own_lib = SpectrumStore().lib_id
    ll = {arm: torch.zeros(index["n_items"], device=device, dtype=torch.float64) for arm in ARMS}
    start = time.monotonic()
    for b in range(index["batches"]):
        z = np.load(batches / f"{b:06d}.npz")
        buf, owner_np, specs = z["buf"], z["owner"], z["spec"]
        k = len(specs)
        owner = torch.from_numpy(owner_np).to(device, non_blocking=True)
        noref, own = buf.copy(), buf.copy()
        shape.views(noref)["mol_ref"][:] = False
        shape.views(own)["lib_id"][:k] = own_lib[specs]
        for arm, host in (("rag", buf), ("rag_noref", noref), ("v2_alias", buf), ("v2", own)):
            out = forwards["rag" if arm.startswith("rag") else "v2"](torch.from_numpy(host).pin_memory())
            ll[arm].index_add_(0, owner, out["spec_ll"][:k].double())
    seconds = time.monotonic() - start
    set_name, control, shard = index["set"], index["control"], tuple(index["shard"])
    _, candidates, _, _ = eval_set(set_name)
    rows, supported = np.asarray(index["rows"]), np.asarray(index["supported"], int)
    subset = candidates[rows]
    out_dir.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        scores = np.full(subset.height, np.nan)
        scores[supported] = ll[arm].cpu().numpy()
        path = shard_path(out_dir / f"{set_name}_{arm}{'_' + control if control else ''}.parquet", shard)
        subset.select("qid", "ik14", "metric_key").with_columns(pl.Series("row", rows),
                                                                pl.Series("fwd_ll", scores)).write_parquet(path)
        meta = {"rag_ckpt": str(rag_ckpt), "base_ckpt": str(base_ckpt), "arm": arm, "set": set_name,
                "control": control, "shard": list(shard), "candidates": subset.height, "scored": index["n_items"],
                "seconds": seconds, "candidates_per_second": index["n_items"] / seconds, "arms_per_pass": len(ARMS),
                "collation_seconds": index["seconds"], "collation_workers": index["workers"]}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"{index['n_items']} candidates x {len(ARMS)} arms replayed in {seconds:.0f} s "
          f"({index['n_items'] / seconds:.0f} candidates/s)", flush=True)
    if cleanup:
        for f in batches.glob("*.npz"):
            f.unlink()


def shard_path(out: Path, shard: tuple[int, int]) -> Path:
    return out if shard[1] == 1 else out.with_name(f"{out.stem}.shard{shard[0]}of{shard[1]}.parquet")


def merge(out: Path, n: int, set_name: str) -> None:
    """Join `score`/`arms` shard files of `out` (those present of n) into `out`, in candidate order; rows of
    queries in absent shards stay NaN (`report` reads only the queries every file covers)."""
    _, candidates, _, _ = eval_set(set_name)
    present = [i for i in range(n) if shard_path(out, (i, n)).exists()]
    frame = pl.concat([pl.read_parquet(shard_path(out, (i, n))) for i in present])
    scores = np.full(candidates.height, np.nan)
    rows = frame["row"].to_numpy()
    assert len(np.unique(rows)) == len(rows), "shards overlap"
    scores[rows] = frame["fwd_ll"].to_numpy()
    candidates.select("qid", "ik14", "metric_key").with_columns(pl.Series("fwd_ll", scores)).write_parquet(out)
    metas = [json.loads(shard_path(out, (i, n)).with_suffix(".json").read_text()) for i in present]
    meta = metas[0] | {"shard": None, "shards_present": present, "shards": n,
                       "candidates": sum(m["candidates"] for m in metas), "scored": sum(m["scored"] for m in metas),
                       "seconds": sum(m["seconds"] for m in metas)}
    meta["candidates_per_second"] = meta["scored"] / meta["seconds"]
    meta["covered_qids"] = sorted(set(frame["qid"].to_list()))
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("config", "covered_qids")}), flush=True)


_REL: dict = {}


def _relations_init(set_name: str, config: Path, neighbours: Path) -> None:
    """Worker state: the stores and pool as maps, and the parent's serving neighbours (`Neighbours.share`) mapped
    rather than rebuilt, so the workers hold one page-cache copy between them."""
    from casmi.forward.rag import RagSettings, ReferenceContext
    from casmi.forward.rag_relations import Coverage
    from casmi.forward.train import TrainConfig

    cfg = parse_config(TrainConfig(), ["--config", str(config)])
    spectra = SpectrumStore()
    _REL.update(store=open_store(SETS[set_name][2]), spectra=spectra,
                ctx=ReferenceContext(RagSettings(), Neighbours.mapped(neighbours)),
                coverage=Coverage(spectra, cfg.max_peaks, cfg.intensity_power))


def _relations_chunk(work: list[tuple[int, int, list[int]]]) -> list[dict]:
    from casmi.forward.rag_relations import sites

    store, spectra, ctx, coverage = _REL["store"], _REL["spectra"], _REL["ctx"], _REL["coverage"]
    out = []
    for row, store_row, specs in work:
        rec = {"row": row, "relation": "no reference", "target_sites": None, "reference_sites": None,
               "heavy_gap": None}
        a = ctx.assign(store_row, spectra, specs) if store.status[store_row] != 2 else None
        if a is not None:
            s = sites(store, store_row, ctx, a.mol)
            rec |= {"relation": s.relation, "target_sites": len(s.target_sites),
                    "reference_sites": len(s.reference_sites), "heavy_gap": int(abs(s.delta.sum() - s.delta[1]))}
            rec |= {f"cov_{k}": v for k, v in coverage(store, store_row, ctx, a, specs, s).items()}
        out.append(rec)
    return out


def relations(config: Path, set_name: str, out: Path, workers: int, rivals: int = 4) -> None:
    """CPU: for each query's truth and up to `rivals` same-formula rivals (distinct metric keys: W1's first half
    of them, the rest a fixed random draw), the candidate's relation to its serving reference (`rag_relations.Sites.relation`) and the
    query-peak weight each reference channel reaches (`rag_relations.Coverage`)."""
    queries, candidates, _, _ = eval_set(set_name)
    spectra = dict(queries.select("qid", "spectra").iter_rows())
    truth = dict(queries.select("qid", "metric_key").iter_rows())
    rng = np.random.default_rng(0)
    frame = candidates.with_row_index("row").select("row", "qid", "metric_key", "store_row")
    measure = np.zeros(frame.height, bool)
    for (qid,), rows in frame.group_by("qid", maintain_order=True):
        first = rows.unique("metric_key", keep="first", maintain_order=True).filter(pl.col("metric_key").is_not_null())
        is_truth = first["metric_key"] == truth[qid]
        measure[first.filter(is_truth)["row"].to_numpy()] = True
        other = first.filter(~is_truth)["row"].to_numpy().copy()  # W1 order: the strongest retrieval rivals first
        measure[other[: rivals // 2]] = True
        measure[rng.permutation(other[rivals // 2 :])[: rivals - rivals // 2]] = True
    work = [(int(r), int(sr), list(spectra[q]))
            for r, q, sr in frame.filter(pl.Series(measure)).select("row", "qid", "store_row").iter_rows()]
    chunks = [work[i:i + 100] for i in range(0, len(work), 100)]
    start = time.monotonic()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.stem}-neighbours-") as shared:
        serving_neighbours(set_name, candidates).share(Path(shared))
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"), initializer=_relations_init,
                                 initargs=(set_name, config, Path(shared))) as ex:
            recs = [r for part in ex.map(_relations_chunk, chunks) for r in part]
    table = pl.DataFrame(recs, infer_schema_length=None).sort("row")
    table = frame.select("row", "qid", "metric_key").join(table, on="row").with_columns(
        is_truth=pl.col("metric_key") == pl.col("qid").replace_strict(truth, return_dtype=pl.String))
    table.write_parquet(out)
    print(f"{table.height} rows in {time.monotonic() - start:.0f} s", flush=True)
    cov = [c for c in table.columns if c.startswith("cov_")]
    print(table.group_by("is_truth", "relation")
          .agg(pl.len(), *[pl.col(c).fill_nan(None).mean() for c in cov]).sort("is_truth", "relation"), flush=True)


def candidate_similarity(set_name: str, candidates: pl.DataFrame) -> np.ndarray:
    """Per candidate row, the Tanimoto of its nearest serving reference (0 when it has none)."""
    nb = exclude_listed(Neighbours.load(SETS[set_name][3]), candidates)
    rows = candidates["store_row"].to_numpy()
    t = np.searchsorted(nb.rows, rows) if nb.rows is not None else rows
    return np.where(nb.mol[t, 0] >= 0, nb.sim[t, 0], 0.0)


def truth_similarity(set_name: str, queries: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    """Per query, the Tanimoto of the reference the truth is actually assigned (`ReferenceContext.assign`
    with the query's spectra; null when the truth is not shortlisted or has no reference)."""
    from casmi.forward.rag import RagSettings, ReferenceContext

    ctx = ReferenceContext(RagSettings(), exclude_listed(Neighbours.load(SETS[set_name][3]), candidates),
                           ref_store=MolStore(ROOT / "data/molstore/corpus"))
    spectra = SpectrumStore()
    truth = candidates.join(queries.select("qid", "spectra", pl.col("metric_key").alias("truth")), on="qid").filter(
        pl.col("metric_key") == pl.col("truth")).unique("qid", keep="first", maintain_order=True)
    sims = []
    for row, specs in truth.select("store_row", "spectra").iter_rows():
        a = ctx.assign(int(row), spectra, list(specs))
        sims.append(None if a is None else a.similarity)
    return truth.select("qid").with_columns(pl.Series("ref_sim", sims, dtype=pl.Float64))


def similarity_prior(dev_scores: Path, report_scores: Path, out: Path) -> None:
    """Control: a score file of `report_scores` plus lambda times the candidate's nearest reference similarity,
    lambda maximising the dev equal-cell macro MRR@25 of `dev_scores` plus the same prior."""
    dq, dc, _, _ = eval_set("dev")
    rq, rc, _, _ = eval_set("report")
    d_ll, r_ll = pl.read_parquet(dev_scores)["fwd_ll"].to_numpy(), pl.read_parquet(report_scores)["fwd_ll"].to_numpy()
    d_sim, r_sim = candidate_similarity("dev", dc), candidate_similarity("report", rc)
    grid = np.r_[0.0, np.geomspace(0.1, 100, 31)]
    macro = [query_ranks(dq, dc, d_ll + lam * d_sim).group_by("cell").agg(pl.col("rr25").mean())["rr25"].mean()
             for lam in grid]
    lam = float(grid[int(np.argmax(macro))])
    rc.select("qid", "ik14", "metric_key").with_columns(pl.Series("fwd_ll", r_ll + lam * r_sim)).write_parquet(out)
    out.with_suffix(".json").write_text(json.dumps({"lambda": lam, "dev_macro_mrr25": dict(zip(grid.tolist(), macro, strict=True)),
                                                    "dev_scores": str(dev_scores), "report_scores": str(report_scores)}, indent=2))
    print(f"lambda {lam}: dev macro {max(macro):.4f} (lambda 0: {macro[0]:.4f})", flush=True)


def _bins(sim: pl.Expr) -> pl.Expr:
    labels = [f"[{a:.1f},{min(b, 1):.1f}{']' if b > 1 else ')'}" for a, b in zip(SIM_BINS[:-1], SIM_BINS[1:], strict=True)]
    return sim.cut(list(SIM_BINS[1:-1]), labels=labels, left_closed=True).cast(pl.String).fill_null("no reference")


def report(score_paths: list[Path], set_name: str, out: Path, draws: int = 10000, exclude: Path | None = None,
           relations_path: Path | None = None) -> dict:
    """Per-group MRR@25 and top-1 of each score file, and every file's paired bootstrap difference from the first
    (95% interval, queries resampled within each cell). Groups: the headline equal-cell macro over np/pub C2/C3,
    pool, cell, the truth's assigned reference similarity bin, and pool x bin. `exclude`: a parquet whose `qid`s
    are left out (a sensitivity readout, e.g. queries whose spectrum near-copies the truth reference's).
    `relations_path` (`relations`' output) adds both macros split by the truth's relation to its reference,
    and per rival relation the rate at which the truth outscores a measured same-formula rival."""
    queries, candidates, _, _ = eval_set(set_name)
    if exclude is not None:
        queries = queries.filter(~pl.col("qid").is_in(pl.read_parquet(exclude)["qid"].to_list()))
    names = [p.stem for p in score_paths]
    # Only the queries every file scored (a control may cover a query subsample: `merge`'s covered_qids).
    covered = set(queries["qid"].to_list())
    for path in score_paths:
        meta = path.with_suffix(".json")
        if meta.exists() and "covered_qids" in (m := json.loads(meta.read_text())):
            covered &= set(m["covered_qids"])
    queries = queries.filter(pl.col("qid").is_in(sorted(covered)))
    table = queries.select("qid", "pool", "cell").join(truth_similarity(set_name, queries, candidates), on="qid",
                                                       how="left").with_columns(_bins(pl.col("ref_sim")).alias("bin"))
    rel = pl.read_parquet(relations_path) if relations_path is not None else None
    if rel is not None:
        table = table.join(rel.filter("is_truth").select("qid", pl.col("relation").alias("truth_relation")),
                           on="qid", how="left").with_columns(pl.col("truth_relation").fill_null("not measured"))
    best_of_key = []
    for name, path in zip(names, score_paths, strict=True):
        frame = pl.read_parquet(path)
        assert frame.select("qid", "ik14").equals(candidates.select("qid", "ik14")), f"{path}: rows differ"
        best_of_key.append(frame.group_by("qid", "metric_key").agg(pl.col("fwd_ll").fill_nan(None).max().alias(name)))
        ranks = query_ranks(queries, candidates, frame["fwd_ll"].to_numpy())
        table = table.join(ranks.select("qid", pl.col("rr25").alias(f"rr_{name}"), pl.col("top1").alias(f"t1_{name}")),
                           on="qid")
    rng = np.random.default_rng(0)

    def summarise(rows: pl.DataFrame, macro: bool) -> dict:
        cells = sorted(set(rows["cell"])) if macro else [None]
        parts = [rows.filter(pl.col("cell") == c) if c else rows for c in cells]
        idx = [rng.integers(0, len(p), size=(draws, len(p))) for p in parts]
        entry = {"n": rows.height, "ref_sim_median": rows["ref_sim"].median()}
        first = [p[f"rr_{names[0]}"].to_numpy() for p in parts]
        for name in names:
            rr = [p[f"rr_{name}"].to_numpy() for p in parts]
            t1 = [p[f"t1_{name}"].to_numpy() for p in parts]
            entry[name] = {"mrr25": float(np.mean([x.mean() for x in rr])), "top1": float(np.mean([x.mean() for x in t1]))}
            if name != names[0]:
                diffs = [r - f for r, f in zip(rr, first, strict=True)]
                boot = np.mean([d[i].mean(1) for d, i in zip(diffs, idx, strict=True)], axis=0)
                entry[name]["delta_mrr25"] = float(np.mean([d.mean() for d in diffs]))
                entry[name]["ci95"] = np.quantile(boot, [0.025, 0.975]).round(4).tolist()
        return entry

    groups = []
    for label, cells in (("macro np/pub C2/C3", HEADLINE_CELLS), ("macro e180 C2/C3", E180_CELLS)):
        cond = pl.col("cell").is_in(cells)
        groups += [(label, cond, True)]
        groups += [(f"{label}, bin={b}", cond & (pl.col("bin") == b), True) for b in sorted(set(table["bin"]))]
    if rel is not None:
        for label, cells in (("macro np/pub C2/C3", HEADLINE_CELLS), ("macro e180 C2/C3", E180_CELLS)):
            groups += [(f"{label}, truth relation={r}", pl.col("cell").is_in(cells) & (pl.col("truth_relation") == r),
                        True) for r in sorted(set(table["truth_relation"]))]
    groups += [(f"pool={p}", pl.col("pool") == p, False) for p in sorted(set(table["pool"]))]
    groups += [(f"cell={c}", pl.col("cell") == c, False) for c in sorted(set(table["cell"]))]
    groups += [(f"pool={p},bin={b}", (pl.col("pool") == p) & (pl.col("bin") == b), False)
               for p in sorted(set(table["pool"])) for b in sorted(set(table["bin"]))]
    result = {"set": set_name, "files": [str(p) for p in score_paths], "queries": queries.height,
              "excluded": str(exclude) if exclude else None, "groups": {}}
    for label, cond, macro in groups:
        rows = table.filter(cond)
        if rows.height:
            result["groups"][label] = summarise(rows, macro)
    if rel is not None:
        result["pairwise"] = pairwise_by_relation(table, rel, best_of_key, names, rng, draws)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return result


def pairwise_by_relation(table: pl.DataFrame, rel: pl.DataFrame, best_of_key: list[pl.DataFrame],
                         names: list[str], rng: np.random.Generator, draws: int) -> dict:
    """Per (cell group, rival relation): how often each score file puts the truth above a measured rival
    (ties half; a metric key scores its best row), and each file's paired difference from the first with a
    95% interval from resampling queries."""
    scores = best_of_key[0]
    for frame in best_of_key[1:]:
        scores = scores.join(frame, on=("qid", "metric_key"), how="left")
    truth = scores.join(rel.filter("is_truth").select("qid", "metric_key"), on=("qid", "metric_key"))
    rivals = rel.filter(~pl.col("is_truth")).select("qid", "metric_key", pl.col("relation").alias("rival_relation"))
    pairs = (rivals.join(scores, on=("qid", "metric_key"))
             .join(truth.drop("metric_key"), on="qid", suffix="_truth")
             .join(table.select("qid", "cell", "truth_relation"), on="qid"))
    for name in names:
        t, r = pl.col(f"{name}_truth").fill_null(-np.inf), pl.col(name).fill_null(-np.inf)
        pairs = pairs.with_columns(((t > r).cast(pl.Float64) + 0.5 * (t == r).cast(pl.Float64)).alias(f"win_{name}"))
    out = {}
    for label, cells in (("np/pub C2/C3", HEADLINE_CELLS), ("e180 C2/C3", E180_CELLS)):
        part = pairs.filter(pl.col("cell").is_in(cells))
        for relation in ["all", *sorted(set(part["rival_relation"]))]:
            rows = part if relation == "all" else part.filter(pl.col("rival_relation") == relation)
            if not rows.height:
                continue
            per_q = rows.group_by("qid").agg(pl.len(), *[pl.col(f"win_{n}").mean() for n in names])
            entry = {"pairs": rows.height, "queries": per_q.height}
            idx = rng.integers(0, per_q.height, size=(draws, per_q.height))
            w = per_q["len"].to_numpy().astype(np.float64)
            first = per_q[f"win_{names[0]}"].to_numpy()
            for name in names:
                x = per_q[f"win_{name}"].to_numpy()
                entry[name] = {"truth_wins": float((x * w).sum() / w.sum())}
                if name != names[0]:
                    d = x - first
                    boot = (d[idx] * w[idx]).sum(1) / w[idx].sum(1)
                    entry[name]["delta"] = float((d * w).sum() / w.sum())
                    entry[name]["ci95"] = np.quantile(boot, [0.025, 0.975]).round(4).tolist()
            out[f"{label}, rival relation={relation}"] = entry
    return out


def prepare_dev(config: Path, out: Path, pair_budget: int, workers: int) -> None:
    """A `RankingEvaluator` manifest of the FCP dev rows collated with references by `config`'s recipe."""
    from casmi.forward.rag import make_rag_collator
    from casmi.forward.score import PackedItems
    from casmi.forward.train import TrainConfig, fit_batch_shape

    cfg = parse_config(TrainConfig(), ["--config", str(config)])
    out = out.resolve()
    protocol = json.loads((FCP / "protocol.json").read_text())
    queries, candidates, store_spec, neighbours_path = eval_set("dev")
    spectra = SpectrumStore()
    store = open_store(store_spec)
    supported, items = _items(queries, candidates, store)
    R = cfg.spectra_per_mol
    units = [(i, m, specs[j:j + R]) for i, (m, specs) in enumerate(items) for j in range(0, len(specs), R)]
    costs = item_costs(store, np.diff(spectra.peak_off), [(m, s) for _, m, s in units], cfg.max_peaks)
    shape = fit_batch_shape(costs, cfg, pair_budget)
    collator = make_rag_collator(spectra, shape, cfg.rag, serving_neighbours("dev", candidates),
                                 max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    batchdir = out / "batches"
    batchdir.mkdir(parents=True, exist_ok=True)
    records = []
    loader = DataLoader(PackedItems(store, collator, units, costs), batch_size=None, num_workers=workers)
    for i, batch in enumerate(loader):
        buf, owner = batchdir / f"{i:06d}.npy", batchdir / f"{i:06d}_owner.npy"
        np.save(buf, batch["buf"].numpy())
        np.save(owner, batch["owner"].numpy())
        records.append({"buffer": str(buf.relative_to(ROOT)), "buffer_sha256": sha256(buf),
                        "owner": str(owner.relative_to(ROOT)), "owner_sha256": sha256(owner),
                        "n_spectra": batch["n_spectra"]})
    index = out / "batches.json"
    index.write_text(json.dumps({"shape": asdict(shape), "batches": records, "n_items": len(items),
                                 "candidate_indices": supported.tolist()}, indent=2))
    manifest = {k: protocol[k] for k in ("version", "status", "selection", "metric", "dev_ids", "collation_config")}
    manifest["inputs"] = {name: protocol["inputs"][name] for name in ("dev_queries", "dev_candidates",
                                                                      "metric_implementation")}
    manifest["inputs"]["batches_index"] = {"path": str(index.relative_to(ROOT)), "sha256": sha256(index)}
    manifest["reference"] = {
        "rag": asdict(cfg.rag), "rule": "exclude_listed",
        "files": {str(p.relative_to(ROOT)): sha256(p) for p in (neighbours_path, REF / "pool_spec.npy",
                                                                REF / "pool_ann_off.npy",
                                                                REF / "structure_keys.parquet")}}
    manifest["evaluation_pair_budget"] = pair_budget
    (out / "protocol.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(records)} batches, {len(items)} candidates; shape {shape}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "prepare-dev", "score", "collate", "arms", "merge", "prior",
                                         "relations", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--base-ckpt", type=Path, default=ROOT / "runs/forward/v2/best.pt")
    ap.add_argument("--set", default="report", choices=sorted(SETS))
    ap.add_argument("--scores", type=Path, nargs="*")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--lib-alias", action="store_true", help="fwd-v2: condition on the aliased library rows")
    ap.add_argument("--control", default="", choices=["", "shuffled", "leave-self-out"])
    ap.add_argument("--pair-budget", type=int, default=400_000)  # the FCP protocol's
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--batches", type=Path, help="arms: a `collate` output directory")
    ap.add_argument("--cleanup", action="store_true", help="arms: delete the replayed batch files")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--exclude", type=Path, help="report: a parquet of qids to leave out")
    ap.add_argument("--relations", type=Path, help="report: `relations` output, for the relation breakdowns")
    args = ap.parse_args()
    if args.step == "build":
        build_report_set(args.out, args.workers)
    elif args.step == "prepare-dev":
        prepare_dev(args.config, args.out, args.pair_budget, args.workers)
    elif args.step == "score":
        score(args.ckpt, args.set, args.out, no_reference=args.no_reference, lib_alias=args.lib_alias,
              control=args.control, workers=args.workers, shard=(args.shard, args.shards))
    elif args.step == "collate":
        print(collate_arms(args.config, args.set, args.out, control=args.control, workers=args.workers,
                           shard=(args.shard, args.shards)))
    elif args.step == "arms":
        replay_arms(args.ckpt, args.base_ckpt, args.batches, args.out, cleanup=args.cleanup)
    elif args.step == "merge":
        merge(args.out, args.shards, args.set)
    elif args.step == "relations":
        relations(args.config, args.set, args.out, args.workers)
    elif args.step == "prior":
        similarity_prior(args.scores[0], args.scores[1], args.out)
    else:
        groups = report(args.scores, args.set, args.out, exclude=args.exclude, relations_path=args.relations)["groups"]
        print(json.dumps({k: groups[k] for k in ("macro np/pub C2/C3", "macro e180 C2/C3") if k in groups}, indent=2))


if __name__ == "__main__":
    main()
