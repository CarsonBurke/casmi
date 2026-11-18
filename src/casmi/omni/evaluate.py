"""An omni network on W1's evaluation shortlist, against W1 and a paired reference network: the design doc's gate
that every ladder arm is also read against W1 on the evaluation cells (`docs/history/omni-model-2026-11-15.md`),
the competition's metric beside S1's sel.

    python -m casmi.omni.evaluate build                       # CPU: the table, its store and spectra (OUT)
    python -m casmi.omni.evaluate score --ckpt runs/omni/ladder/omni/ema_3020.pt --name omni          # GPU
    python -m casmi.omni.evaluate score --kin runs/e2s/ktrain/kin/ema_16400.pt --name kin                # GPU
    python -m casmi.omni.evaluate report --name omni --reference kin                                     # CPU
    python -m casmi.omni.evaluate report --self-check         # W1 reordered by its own scores is W1 (.5415)
    python -m casmi.omni.evaluate report ... --queries data/tmp/omni_w1_check/overlap/untrained.parquet   # a subset

Rows. W1's stage-2 shortlist (`casmi.e2s.evaluate.W1_SHORT`, the top 500 of stage 1 per query), its (query,
formula) groups that hold a truth (`casmi.e2s.evaluate.formula_rows`): the rows a likelihood score orders without
a cross-formula calibration, as the s0 evaluation read them (ABLATIONS.md, "E2S slice scorer s0: full evaluation").
A query is read through every spectrum a test query could be read through (`readable_spectra`: singly charged
known adducts, high resolution where fwd-v2 trained only on it), all of them, as W1 read its queries; a row whose
structure has no record (status 2) is unscored. Not the trainers' `casmi.e2s.data.training_spectra`: its precursor
error is against the truth's mass, which a test query does not have, and its peak floor is a training choice (it
left 48 pub queries without a spectrum and cut 53 others' spectra, all of which fwd-v2 read).

Scores. A network reads the table in the per-query layout (`TableReader`, the reads' `train.QueryLayout`: per
query its rows in units of `cands` columns, each row against every spectrum of its query) and scores each row with
the score its sel ranks: s = sum_x rho_x log p(x | c) + R(c) (`train.QueryRead`; rung 2's plain sum with Q and R
off), bf16. Two kinds of network: an omni run's checkpoint (`--ckpt`: an ema_<step>.pt, its run's own config) and a
rung 2 kinetics checkpoint (`--kin`) read as the whole model's control reads it (`KIN_NETWORK`: S and E loaded,
its own gate, no Q and no R, the library's weights dropped, as every omni arm drops them: `train.load_kinetics`).
The edges are counted once under the kinetics emission's isotope rows (`count`), the reads' window cap the widest.
With R's list term R_list is added per query over its whole list (`train.QueryLayout._run_q`), and
scores/<name>_lists.parquet holds its spread across each query's rows, as read and shuffled (`readout.ListReads`).

Readings (`report`), each per cell (pool x class, as the s0 evaluation's) and paired per query against the
reference (mean difference with a 90% query-bootstrap interval, `casmi.e2s.evaluate.paired`):
  same formula   unweighted RR@25 among the truth's formula, expected ties, unscored rows last
                 (`casmi.e2s.evaluate.same_formula`), beside fwd-v2's `fwd_ll` and `fwd_readout` on the same rows,
                 each also a paired rival: `fwd_readout` is the score W1's stage 2 holds.
  headline       W1 with each truth-present formula group's shortlist rows reordered by the score: the group keeps
                 W1's positions (the sorted W1 scores, `rank_score` and its non-NP twin each) and the score decides
                 which row takes which (`within_formula`). So the score changes nothing across formulas, the one
                 thing it cannot be compared on, and the headline is W1's own with the score's same-formula
                 judgement in place of W1's: MRR@25 at obscurity 1 with the non-NP mix under the study's weights
                 (`casmi.eval.report.report`), W1's .5415 by itself (`--self-check`). A row outside the scored
                 groups keeps W1's score; a truth off the shortlist scores 0 as in W1.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.e2s import evaluate as e2s_eval
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.e2s.ktrain import CostTables, count_universe, keys_of
from casmi.eval.report import NON_NP_SHARE, TIES
from casmi.eval.report import report as cell_report
from casmi.omni import data as odata
from casmi.omni import train as otrain
from casmi.omni.model import OmniModel
from casmi.queries import read_queries
from casmi.rank import KEYS, shortlist_view, stage2_shortlist
from casmi.studies.fgate_standalone import QUERIES, per_query

OUT = otrain.ROOT / "data/e2s/omni/w1"
KIN_NETWORK = "omni-control"  # the ladder preset a rung 2 checkpoint is read as (`--kin`)
COUNT_HITS = 32  # the edge count's window cap (rung 2's count's); the reads' is the widest window it saw
GROUP = ["qid", "formula"]
RANKS = ("rank_score", "rank_score_non_np")
UNSCORED = 2  # `casmi.molstore` status of a structure without a record


# ------------------------------------------------------------------------------------------------------ build


def table() -> pl.DataFrame:
    """W1's truth-present formula groups (qid, ik14, formula, is_true, fwd_ll, fwd_readout) with their SMILES."""
    smiles = pl.read_parquet(e2s_eval.W1_SHORT, columns=[*KEYS, "smiles"])
    t = e2s_eval.formula_rows("W1").join(smiles, on=KEYS, how="left", maintain_order="left")
    assert t["smiles"].null_count() == 0, "a shortlist row without its SMILES"
    return t


def readable_spectra(spectra, high_res_only: bool) -> np.ndarray:
    """Per corpus spectrum, whether a query may be read through it, from its own label-free fields alone: a known,
    singly charged adduct (the emission annotates peaks under it) and, with `high_res_only`, high resolution."""
    adduct = np.maximum(spectra.adduct_id, 0)
    ok = (spectra.adduct_id >= 0) & (np.abs(spectra.adducts.charge[adduct]) == 1)
    return ok & spectra.high_res if high_res_only else ok


def query_spectra(qids: pl.Series, usable: np.ndarray) -> pl.DataFrame:
    """(qid, spectra): each query's `usable` spectra (a bool per corpus spectrum), sorted; an empty list where it has
    none."""
    q = read_queries(e2s_eval.SPLIT_QUERIES).filter(pl.col("qid").is_in(qids.implode()))
    keep = [sorted(int(s) for s in sp if usable[s]) for sp in q["spectra"].to_list()]
    return q.select(pl.col("qid").cast(pl.UInt32), spectra=pl.Series(keep, dtype=pl.List(pl.Int64)))


def build(out: Path, workers: int = 8) -> None:
    """The table (`table.parquet`: the rows, their store `row` and whether they are scored, `ok`), the queries'
    spectra (`queries.parquet`), the rows' records packed (`packed/`, `kpack.pack_store`: each distinct SMILES once)
    and the spectra packed (`spectra/`, fwd-v2's peak cut and intensity power, as ksel packs S1's)."""
    from casmi.e2s.kgroups import FWD_V2, records
    from casmi.e2s.kpack import pack_store
    from casmi.forward.score import load_model
    from casmi.molstore import MolStore, mol_cache
    from casmi.receipt import file_digest
    from casmi.spectra import SpectrumStore

    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    out.mkdir(parents=True, exist_ok=True)
    t = table()
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    spectra = SpectrumStore()
    q = query_spectra(t["qid"].unique(), readable_spectra(spectra, fwd_cfg.high_res_only))
    log(f"{t.height} rows of {t['qid'].n_unique()} queries; {q.filter(pl.col('spectra').list.len() == 0).height} "
        "queries without a usable spectrum")
    smiles = pl.Series(list(dict.fromkeys(t["smiles"].to_list())), dtype=pl.String)
    located = smiles.to_frame("smiles").join(records(smiles, workers, log), on="smiles", how="left", maintain_order="left")
    mols = MolStore(mol_cache())  # opened after `records`, so its view covers what they appended
    pack_store([(mols, int(i)) for i in located["idx"].to_list()], out / "packed")
    log("packed")
    has_record = np.load(out / "packed/status.npy") != UNSCORED
    row_of = {s: n for n, s in enumerate(smiles.to_list())}
    rows = np.array([row_of[s] for s in t["smiles"].to_list()], np.int64)
    has_spectra = t.select("qid").join(q.select("qid", n=pl.col("spectra").list.len()), on="qid", how="left",
                                       maintain_order="left")["n"].fill_null(0).to_numpy() > 0
    t = t.drop("smiles").with_columns(row=pl.Series(rows), ok=pl.Series(has_record[rows] & has_spectra))
    t.write_parquet(out / "table.parquet")
    q.write_parquet(out / "queries.parquet")
    ids = np.unique(np.concatenate([np.asarray(s, np.int64) for s in q["spectra"].to_list()]))
    PackedSpectra.build(spectra, ids, max_peaks=fwd_cfg.max_peaks, power=fwd_cfg.intensity_power).save(out / "spectra")
    summary = {"rows": t.height, "queries": t["qid"].n_unique(), "truths": int(t["is_true"].sum()),
               "scored_rows": int(t["ok"].sum()), "records": len(smiles), "records_missing": int((~has_record).sum()),
               "queries_without_spectra": q.filter(pl.col("spectra").list.len() == 0)["qid"].to_list(),
               "spectra": len(ids), "spectra_per_query": float(q["spectra"].list.len().mean()),
               "instances": int(t.filter("ok").join(q, on="qid")["spectra"].list.len().sum()),
               "inputs": {"shortlist": file_digest(e2s_eval.W1_SHORT), "served": file_digest(e2s_eval.SERVED),
                          "queries": file_digest(e2s_eval.SPLIT_QUERIES)},
               "seconds": time.monotonic() - t0}
    (out / "build.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps(summary))


# ------------------------------------------------------------------------------------------------------ score


def read_cells(t: pl.DataFrame, q: pl.DataFrame) -> odata.QueryCells:
    """The table's scored rows as per-query cells (`data.QueryCells`): a cell per row (its id the row's table
    index), its store row against every spectrum of its query (queries numbered in `q`'s order)."""
    terms = (t.with_row_index("cell").filter("ok").select("cell", "qid", "row")
             .join(q.with_row_index("query"), on="qid").explode("spectra", empty_as_null=False))
    return odata.QueryCells.of_terms(terms["cell"].to_numpy(), terms["query"].to_numpy(), terms["row"].to_numpy(),
                                     terms["spectra"].to_numpy())


class TableReader(otrain.QueryLayout):
    """A candidate table's read set (`read_cells` in a `data.QueryReadSet` of `cfg.cands` columns) read as the
    training reads are (`train.QueryLayout`: one unit shape at `eval_pairs`, `read_shapes` graphs by fragment
    chunks), bf16 alone. Call it for the score of each cell id (NaN for ids it does not read; R_list added per
    query with R's list term), the overflow count and R_list's diagnostic per query (`readout.ListReads`; None
    without the list term)."""

    def __init__(self, cfg: otrain.OConfig, hits: int, device, rs: odata.QueryReadSet, edges: Path,
                 raw_peaks: np.ndarray | None):
        self.cfg, self.hits, self.device = cfg, hits, device
        # Read shapes carry raw peak counts for the kinetics emission (its cut flag) and for Q (`QueryReader`'s).
        self.raw_peaks = raw_peaks if cfg.emission == "kinetics" or cfg.query else None
        self.qsets = {rs.name: rs}
        self.cts = {rs.name: CostTables(rs.store, rs.spectra, edges)}
        self._fit(cfg)

    @torch.no_grad()
    def __call__(self) -> tuple[np.ndarray, int, np.ndarray | None]:
        (name,) = self.qsets
        r = self._run_q(name, self.bf16)
        return r["score"], r["over"], r["lists"]


def in_tree(path: str) -> str:
    """A path a run recorded as the file it names, the same from the tree and from any snapshot of it. A run in a
    snapshot (`scripts/omni/snap_submit.py`: `<tree>/.snap/<hash>/...`, its data and runs links to the tree's)
    records paths through that snapshot, which is pruned while the files it links are not: the part after the
    innermost `.snap/<hash>` is read in this tree (ROOT, itself a snapshot when this runs in one), then resolved
    through the links. A string that is not an absolute path (a name, or "" for unset) is no path and is kept."""
    p = Path(path)
    if not p.is_absolute():
        return path
    if ".snap" in p.parts:
        snap = len(p.parts) - 1 - p.parts[::-1].index(".snap")
        p = otrain.ROOT.joinpath(*p.parts[snap + 2 :])
    return str(p.resolve())


def run_config(recorded: dict) -> otrain.OConfig:
    """The `OConfig` a run recorded (`asdict`; JSON's lists back to tuples), its paths in this tree (`in_tree`).
    For reads (its network and read fields): a field this tree no longer has (a training choice since removed, as
    the two-stream runs' `nll`) is dropped, so the config is not the run's training (`nll` "none" reads back with the
    likelihood on), and a combination this tree no longer trains (group units with phase B) is refused, the run then
    read with its snapshot's code (its recorded paths are in .snap/<id>/)."""
    out = {}
    for f in fields(otrain.OConfig):
        if f.name in recorded:
            v = recorded[f.name]
            out[f.name] = tuple(v) if isinstance(v, list) else in_tree(v) if isinstance(v, str) else v
    try:
        return otrain.OConfig(**out)
    except ValueError as e:
        raise ValueError(f"run {recorded.get('ladder')!r}: a configuration this tree does not train ({e}); read it with "
                         "its snapshot's code") from e


def network(ckpt: Path | None, kin: Path | None) -> tuple[otrain.OConfig, OmniModel, dict]:
    """The network to read and its config: an omni run's checkpoint (its weights under its run's config), or a
    rung 2 kinetics checkpoint loaded as `KIN_NETWORK` loads it (`train.load_kinetics`); and what was loaded."""
    from casmi.forward.score import load_model

    if (ckpt is None) == (kin is None):
        raise ValueError("an omni checkpoint or a rung 2 one")
    if ckpt is not None:
        ck = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
        if ck.get("weights") != "ema" or "ladder" not in ck.get("config", {}):
            raise ValueError(f"{ckpt}: not an omni run's averaged weights (`train`'s ema_<step>.pt)")
        cfg = run_config(ck["config"])
    else:
        cfg = otrain.OConfig(**otrain.LADDER[KIN_NETWORK] | {"ladder": KIN_NETWORK, "init": str(kin)})
    _, tcfg = load_model(Path(cfg.fwd), torch.device("cpu"))
    model_cfg = cfg.model(tcfg.model)
    net = OmniModel(cfg.omni(model_cfg, otrain.kinetics_adducts(cfg, model_cfg)))
    if ckpt is not None:
        if asdict(model_cfg) != ck["model_config"]:  # a non-shape field would load and read as another network
            raise ValueError(f"{ckpt}: its run's model config is not the one rebuilt from {cfg.fwd}")
        net.load_state_dict(ck["model"])
        record = {"ckpt": str(ckpt), "step": ck["step"], "ladder": cfg.ladder}
    else:
        record = otrain.load_kinetics(net, kin) | {"read_as": KIN_NETWORK}
    return cfg, net, record


def count(out: Path, cfg: otrain.OConfig, keys: np.ndarray, log) -> dict:
    """The edges of every (row, spectrum) the table reads (`edges.npz`), under the kinetics emission's isotope rows
    (`train.isotope_counter`), counted once for every network that reads it."""
    if cfg.emission != "kinetics":
        raise ValueError("the table's edges are counted under the kinetics emission's rows")
    path, done = out / "edges.npz", out / "count.json"
    if not done.exists():  # written last: a count it does not record is redone
        res = count_universe(PackedStore(out / "packed"), PackedSpectra.load(out / "spectra"), keys,
                             replace(cfg, count_hits=COUNT_HITS), path, log, otrain.isotope_counter(torch.device("cuda")))
        done.write_text(json.dumps(res, indent=1) + "\n")
    have = np.load(path)
    assert np.array_equal(have["keys"], keys), f"{path} counts other instances than the table's: rebuild it"
    return json.loads((out / "count.json").read_text())


def score(out: Path, name: str, ckpt: Path | None = None, kin: Path | None = None) -> None:
    """`scores/<name>.parquet` (qid, ik14, score; null where unscored) and `scores/<name>.json`."""
    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    device = torch.device("cuda")
    otrain._Bypasses.installed()  # before any compile
    cfg, net, record = network(ckpt, kin)
    net = net.to(device)
    t = pl.read_parquet(out / "table.parquet")
    store, spectra = PackedStore(out / "packed"), PackedSpectra.load(out / "spectra")
    queries = pl.read_parquet(out / "queries.parquet")
    rs = odata.QueryReadSet("table", store, spectra, read_cells(t, queries), cfg.cands)
    counted = count(out, cfg, np.unique(keys_of(rs.i_mol, rs.i_spec)), log)
    reader = TableReader(cfg, counted["widest"], device, rs, out / "edges.npz", odata.corpus_peak_counts(spectra))
    log(f"{len(rs.cell)} cells; layout {reader.layout}")
    handle = torch.cuda.graph_pool_handle()
    reader.graphs(net, lambda: handle)
    t1 = time.monotonic()
    otrain.prewarm(reader.warm_inputs())
    t2 = time.monotonic()
    by_cell, over, lists = reader()
    t3 = time.monotonic()
    assert over == 0, "a read batch overflowed"
    s = np.full(t.height, np.nan)
    s[: len(by_cell)] = by_cell
    (out / "scores").mkdir(exist_ok=True)
    t.select(*KEYS).with_columns(score=pl.Series(s).fill_nan(None)).write_parquet(out / "scores" / f"{name}.parquet")
    res = {"network": record, "config": {"ladder": cfg.ladder, "query": cfg.query, "readout": cfg.readout,
                                         "readout_list": cfg.readout_list,
                                         "emission": cfg.emission, "cands": cfg.cands, "eval_pairs": cfg.eval_pairs},
           "cells": len(rs.cell), "scored": int(np.isfinite(s).sum()), "hits": counted["widest"],
           "layout": reader.layout, "seconds": {"setup": t1 - t0, "graphs": t2 - t1, "read": t3 - t2},
           "peak_vram_gib": torch.cuda.max_memory_reserved(device) / 2**30}
    if lists is not None:  # R_list's spread across each query's candidates, as read and shuffled; per query too
        res["lists"] = otrain.list_summary(lists)
        pl.DataFrame({"qid": queries["qid"].gather(lists[:, 0].astype(np.int64)), "cells": lists[:, 1].astype(np.int64),
                      "sd": lists[:, 2], "sd_shuffled": lists[:, 3]}).write_parquet(out / "scores" / f"{name}_lists.parquet")
    (out / "scores" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    log(json.dumps(res, default=float))


# ----------------------------------------------------------------------------------------------------- report


def within_formula(t: pl.DataFrame, scores: tuple[str, str] = ("score", "score_non_np")) -> pl.DataFrame:
    """`t` (qid, formula, `RANKS`, `scores`) with each (query, formula) group that has a scored row reordered: each
    of `RANKS` by its own of `scores` (W1's served score and its non-NP twin; a score without NP features has one
    order for both), the group's values of it, sorted, going to its rows in the score's order (unscored rows last,
    tied); a run of rows tied on the score takes the mean of its values, so it stays tied. Groups without a scored
    row are unchanged."""
    groups = t.select(GROUP).unique(maintain_order=True).with_row_index("gid")
    gid = t.select(GROUP).join(groups, on=GROUP, how="left", maintain_order="left")["gid"].to_numpy().astype(np.int64)
    rows = np.flatnonzero(t.select(pl.col(scores[0]).is_not_null().any().over(GROUP)).to_series().to_numpy())
    if not len(rows):
        raise ValueError("no row has a score: the scores share no key with the table")
    g = gid[rows]
    out = []
    for c, score in zip(RANKS, scores, strict=True):
        key = t.select(e2s_eval.last(score)).to_series().to_numpy()
        by_score = rows[np.lexsort((-key[rows], g))]
        start = np.r_[True, (gid[by_score][1:] != gid[by_score][:-1]) | (key[by_score][1:] != key[by_score][:-1])]
        block = np.cumsum(start) - 1
        v = t[c].to_numpy().astype(np.float64)
        sorted_v = v[rows[np.lexsort((-v[rows], g))]]  # group by group, as `by_score`
        first = np.flatnonzero(start)
        lo, hi = np.minimum.reduceat(sorted_v, first), np.maximum.reduceat(sorted_v, first)
        # A run of equal values keeps its value exactly: a mean's rounding would split it from equal values elsewhere.
        mean = np.where(lo == hi, lo, np.add.reduceat(sorted_v, first) / np.diff(np.r_[first, len(sorted_v)]))
        new = v.copy()
        new[by_score] = mean[block]
        out.append(pl.Series(c, new))
    return t.with_columns(out)


def w1_view() -> tuple[pl.DataFrame, pl.DataFrame]:
    """W1 as served on the rows its metrics read (`casmi.rank.shortlist_view`; `casmi.e2s.evaluate.replacement`'s
    calls) with each shortlist row's formula, and the queries (qid, pool, cls, and what the weights read)."""
    queries = read_queries(e2s_eval.SPLIT_QUERIES)
    view, short, _ = shortlist_view(*stage2_shortlist(e2s_eval.POOL, e2s_eval.STAGE1, e2s_eval.TOP))
    served = pl.scan_parquet(e2s_eval.SERVED).select(*KEYS, *RANKS).join(view.lazy().select(KEYS), on=KEYS,
                                                                         how="semi").collect()
    w1 = e2s_eval.attach(view.drop(*RANKS), served)
    formula = pl.read_parquet(e2s_eval.W1_SHORT, columns=[*KEYS, "formula"])
    w1 = w1.join(formula, on=KEYS, how="left", maintain_order="left").with_columns(short=pl.Series(short))
    assert w1.filter("short")["formula"].null_count() == 0, "a shortlist row without its formula"
    return w1, queries


def headline(w1: pl.DataFrame, queries: pl.DataFrame, scores: dict[str, pl.DataFrame], reference: str | None,
             context: dict[str, pl.DataFrame] | None = None) -> dict:
    """W1 with its truth-present formula groups reordered by each score (`within_formula`, shortlist rows alone),
    beside W1 and W1 reordered by each `context` score (fwd-v2's on the same rows): the headline under both tie
    definitions, the cell table under midrank ties, and per query the expected-tie RR without the mix paired against
    W1, and each of `scores` against `reference`'s and each context score's."""
    systems, cover = {"W1": w1}, {}
    short = w1.filter("short")
    for name, s in (scores | (context or {})).items():
        moved = e2s_eval.attach(short.select(*KEYS, "formula", "is_true", *RANKS), s.select(*KEYS, "score", "score_non_np"))
        cover[name] = e2s_eval.coverage(moved)
        systems[name] = w1.update(within_formula(moved).select(*KEYS, *RANKS), on=KEYS)
    tables = {n: cell_report(c, queries, "rank_score", 1.0, "midrank")[0] for n, c in systems.items()}
    meta = queries.select(pl.col("qid").cast(pl.UInt32), "pool", "cls")
    rr = {n: meta.join(e2s_eval.expected_rr(c), on="qid", how="left").with_columns(pl.col("rr").fill_null(0.0))
          for n, c in systems.items()}
    rng = np.random.default_rng(0)
    pairs = {(n, "W1") for n in systems if n != "W1"} | {(n, r) for n in scores for r in rivals(scores, reference, context)
                                                          if r != n}
    return {
        "coverage": cover,
        "headline": {e2s_eval.HEADLINE.format(share=NON_NP_SHARE, ties=ties):
                     {n: cell_report(c, queries, "rank_score", 1.0, ties)[1] for n, c in systems.items()} for ties in TIES},
        "cells": {n: tab.select("pool", "cls", "n", "recall", "mrr", "mrr_w", "top1").to_dicts() for n, tab in tables.items()},
        "paired": {f"{a} - {b}": e2s_eval.paired(rr[a].join(rr[b].select("qid", rr_ref="rr"), on="qid"), rng)
                   for a, b in sorted(pairs)},
    }


def rivals(scores: dict, reference: str | None, context: dict | None) -> list[str]:
    """What each score is paired against: `reference`'s score, then each context score (fwd-v2's, the score
    W1's stage 2 already holds, so the pair is what the network adds over it)."""
    return [*([reference] if reference else []), *(context or {})]


def same_formula(t: pl.DataFrame, scores: dict[str, pl.DataFrame], reference: str | None,
                 context: dict[str, pl.DataFrame]) -> dict:
    """`casmi.e2s.evaluate.same_formula` of each score on the table's rows (beside fwd-v2's `fwd_ll` and
    `fwd_readout`), and each score paired per query against `reference`'s and each `context` score's under the same
    policy (unscored last)."""
    meta = pl.read_parquet(QUERIES, columns=["qid", "pool", "cls"])
    rows = t.select(*KEYS, "formula", "is_true", *e2s_eval.REFERENCES["W1"])
    out = {n: e2s_eval.same_formula(rows, s, e2s_eval.REFERENCES["W1"], meta) for n, s in scores.items()}
    per = {n: per_query(e2s_eval.attach(rows, s.select(*KEYS, "score"))
                        .with_columns(e2s_eval.last("score")), "score").join(meta, on="qid")
           for n, s in (scores | context).items()}
    rng = np.random.default_rng(0)
    out["paired"] = {f"{n} - {r}": e2s_eval.paired(per[n].join(per[r].select("qid", rr_ref="rr"), on="qid"), rng)
                     for n in scores for r in rivals(scores, reference, context) if r != n}
    return out


def report(out: Path, names: list[str], reference: str | None, subset: pl.Series | None = None) -> dict:
    """Both readings of the named scores; with `subset` (qids), on those queries alone: the same-formula cells and
    pairs over their rows, the headline under the study weights recomputed over them (`casmi.eval.report.report`
    weighs the queries it is given), e.g. the queries no network trained on (`scripts/omni/w1_overlap.py`)."""
    t = pl.read_parquet(out / "table.parquet")
    if subset is not None:
        t = t.filter(pl.col("qid").is_in(subset.cast(pl.UInt32).implode()))
    scores = {n: e2s_eval.read_scores(out / "scores" / f"{n}.parquet") for n in names}
    context = {c: t.select(*KEYS, score=pl.col(c).cast(pl.Float64), score_non_np=pl.col(c).cast(pl.Float64))
               for c in e2s_eval.REFERENCES["W1"]}
    w1, queries = w1_view()
    if subset is not None:
        queries = queries.filter(pl.col("qid").cast(pl.UInt32).is_in(subset.cast(pl.UInt32).implode()))
    return {"same_formula": same_formula(t, scores, reference, context),
            "headline": headline(w1, queries, scores, reference, context)}


def self_check() -> dict:
    """W1's own scores as the score: every group keeps its order, so the headline is W1's recorded .5415 and every
    paired difference 0."""
    w1, queries = w1_view()
    own = w1.filter("short").select(*KEYS, score="rank_score", score_non_np="rank_score_non_np")
    r = headline(w1, queries, {"W1 by itself": own}, None)
    value = r["headline"][e2s_eval.HEADLINE.format(share=NON_NP_SHARE, ties="midrank")]["W1 by itself"]
    return {"headline": value, "expected": e2s_eval.W1_HEADLINE, "ok": round(value, 4) == e2s_eval.W1_HEADLINE,
            "paired_max_abs": max(abs(c["diff"]) for c in r["paired"]["W1 by itself - W1"].values())}


def show(result: dict) -> None:
    h = result["headline"]
    for definition, by in h["headline"].items():
        print(f"{definition}: " + "  ".join(f"{n} {v:.4f}" for n, v in by.items()))
    for pair, cells in h["paired"].items():
        print(f"\nheadline, paired per query ({e2s_eval.PER_QUERY}): {pair}")
        e2s_eval.show_paired(cells)
    for name, by in result["same_formula"].items():
        if name == "paired":
            continue
        print(f"\nsame formula, {name}: {e2s_eval.SAME_FORMULA}")
        cells = by["all"]["cells"]
        keys = [k for k in cells["score"] if k != "all"] + ["all"]
        print(" " * 14 + " ".join(f"{k:>10}" for k in keys))
        for col, row in cells.items():
            print(f"  {col:<12}" + " ".join(f"{row[k]['rr25'] if row[k]['rr25'] is not None else float('nan'):10.4f}"
                                           for k in keys))
    for pair, cells in result["same_formula"].get("paired", {}).items():
        print(f"\nsame formula, paired per query: {pair}")
        e2s_eval.show_paired(cells)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("build", "score", "report"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ckpt", type=Path, help="score: an omni run's ema_<step>.pt")
    ap.add_argument("--kin", type=Path, help=f"score: a rung 2 kinetics checkpoint, read as {KIN_NETWORK}")
    ap.add_argument("--name", action="append", default=[], help="score: the scores' name; report: one per score")
    ap.add_argument("--reference", help="report: the name every other score is paired against")
    ap.add_argument("--self-check", action="store_true", help="report: W1 reordered by its own scores is W1")
    ap.add_argument("--queries", type=Path, help="report: a parquet whose qid column is the queries to read")
    args = ap.parse_args()
    start = time.monotonic()
    if args.stage == "build":
        build(args.out, args.workers)
    elif args.stage == "score":
        if len(args.name) != 1:
            ap.error("score takes one --name")
        score(args.out, args.name[0], args.ckpt, args.kin)
    elif args.self_check:
        result = self_check()
        print(json.dumps(result))
        (args.out / "self_check.json").write_text(json.dumps(result, indent=1) + "\n")
        if not result["ok"] or result["paired_max_abs"]:
            raise SystemExit("self-check failed")
    else:
        names = list(dict.fromkeys([*args.name, *([args.reference] if args.reference else [])]))
        subset = pl.read_parquet(args.queries, columns=["qid"])["qid"] if args.queries else None
        result = report(args.out, names, args.reference, subset)
        show(result)
        result |= {"queries": str(args.queries) if args.queries else None, "seconds": time.monotonic() - start,
                   "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
        tag = f"_{args.queries.stem}" if args.queries else ""
        (args.out / f"report_{'_'.join(names)}{tag}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
