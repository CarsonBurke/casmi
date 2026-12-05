"""An omni network on W1's evaluation shortlist, against W1 and a paired reference network: the design doc's gate
that every ladder arm is also read against W1 on the evaluation cells (`docs/history/omni-model-2026-11-15.md`),
the competition's metric beside S1's sel.

    python -m casmi.omni.evaluate build                       # CPU: the table, its store and spectra (OUT)
    python -m casmi.omni.evaluate build --all-formulas --out data/e2s/omni/w1-all      # CPU: every formula's rows
    python -m casmi.omni.evaluate build --all-formulas --complement data/e2s/omni/w1 --out data/e2s/omni/w1-rest
    python -m casmi.omni.evaluate build --shortlist SHORTLIST.parquet --panel data/bench/enveda-series/input-v1 --out DIR
    python -m casmi.omni.evaluate degrade --source DIR --out DIR-floor01 --floor 0.01     # CPU: fewer weak peaks
    python -m casmi.omni.evaluate score --read omni=runs/omni/ladder/omni/ema_3020.pt                  # GPU
    python -m casmi.omni.evaluate score --read kin=kin:runs/e2s/ktrain/kin/ema_16400.pt                  # GPU
    python -m casmi.omni.evaluate score --table DIR --table DIR-floor01 --read a=A.pt --read a32=A.pt@fp32  # GPU
    python -m casmi.omni.evaluate score ... --check      # CPU: the read's every pre-read check, then exit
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

Panels. A bench series panel's issued shortlist (`build_panel`) is built alike: every row of every query, all
formulas, read through the panel's own input spectra (its store, whose raw peak counts the reads take), the rows'
truths from its answers; scoring is the same. A panel's served roster (`build_roster_panel`, `--roster`) needs no
bench shortlist: per query the truth and a fixed uniform sample of `--sample` other identities of its formula
(every one when it has fewer) from the shared roster's catalogue (`casmi.roster`), the same rows for every scorer,
read alike. Its RR is among those rows, not the formula's full roster: the whole of both panels' formula rosters
is 7.6M identities, about 6M without a molecule record, and records cost about 31 KB each in the shared cache.

Scores. A network reads the table in the per-query layout (`TableReader`, the reads' `train.QueryLayout`: per
query its rows in units of `cands` columns, each row against every spectrum of its query) and scores each row with
the score its sel ranks: s = sum_x rho_x log p(x | c) + R(c) (`train.QueryRead`; rung 2's plain sum with Q and R
off), under fp16 autocast by default (`score --read NAME=PATH@PRECISION` chooses: fp16 is the serving precision and
about 8x closer to fp32 than bf16 at the same speed, so two reads' comparison carries no bf16 near-tie flips; bf16
only where training-time parity matters). Two kinds of network: an omni run's checkpoint (an ema_<step>.pt, its run's own config)
and a rung 2 kinetics checkpoint (`NAME=kin:PATH`) read as the whole model's control reads it (`KIN_NETWORK`: S and E loaded,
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
import copy
import hashlib
import json
import resource
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import compile_cache
from casmi.device import require_fp32_matmul
from casmi.e2s import evaluate as e2s_eval
from casmi.e2s.kpack import PackedSpectra, PackedStore, rows_id
from casmi.e2s.ktrain import CostTables, count_universe, keys_of
from casmi.eval.report import NON_NP_SHARE, TIES
from casmi.eval.report import report as cell_report
from casmi.forward.model import ForwardConfig
from casmi.fusion import reordered
from casmi.omni import data as odata
from casmi.omni import shapes as oshapes
from casmi.omni import train as otrain
from casmi.omni.model import OmniConfig, OmniModel
from casmi.queries import read_queries
from casmi.rank import KEYS, shortlist_view, stage2_shortlist
from casmi.studies.fgate_standalone import QUERIES, per_query

OUT = otrain.ROOT / "data/e2s/omni/w1"
KIN_NETWORK = "omni-control"  # the ladder preset a rung 2 checkpoint is read as (`--kin`)
COUNT_HITS = 32  # the edge count's window cap (rung 2's count's); the reads' is the widest window it saw
GROUP = ["qid", "formula"]
RANKS = ("rank_score", "rank_score_non_np")
PRECISIONS = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}  # a `Read`'s @PRECISION
UNSCORED = 2  # `casmi.molstore` status of a structure without a record


# ------------------------------------------------------------------------------------------------------ build


def table(all_formulas: bool = False) -> pl.DataFrame:
    """W1's truth-present formula groups (qid, ik14, formula, is_true, fwd_ll, fwd_readout) with their SMILES; with
    `all_formulas` every row of the shortlist, all formulas, as stage 2 ranks them (a ranker over omni's scores
    needs the rows of every formula hypothesis, not the truth's alone)."""
    if all_formulas:
        t = pl.read_parquet(e2s_eval.W1_SHORT, columns=[*KEYS, "formula", "smiles"])
        truth = (pl.scan_parquet(e2s_eval.SERVED).select(*KEYS, "is_true")
                 .join(t.lazy().select(KEYS), on=KEYS, how="semi").collect(engine="streaming"))
        t = t.join(truth, on=KEYS, how="left", validate="1:1", maintain_order="left")
        for name, path in e2s_eval.W1_FORWARD.items():
            t = t.join(pl.read_parquet(path, columns=[*KEYS, name]), on=KEYS, how="left", maintain_order="left")
        assert t["is_true"].null_count() == 0, "a shortlist row W1's served table lacks"
    else:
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


def complement(t: pl.DataFrame, q: pl.DataFrame, scored: list[Path]) -> pl.DataFrame:
    """`t` without the rows a table of `scored` already scores through the very spectra `q` reads its query through
    (a table built under another spectrum filter keeps its rows here, to be read again alike). Their scores join
    this table's exactly only for a network whose row scores do not depend on the list's other rows (no R list
    term: `score` refuses one)."""
    for path in scored:
        same = (pl.read_parquet(path / "queries.parquet").join(q, on="qid", suffix="_now")
                .filter(pl.col("spectra") == pl.col("spectra_now")).select("qid"))
        done = pl.read_parquet(path / "table.parquet", columns=[*KEYS, "ok"]).filter("ok").join(same, on="qid", how="semi")
        t = t.join(done, on=KEYS, how="anti", maintain_order="left")
    return t


def build(out: Path, workers: int = 8, all_formulas: bool = False, scored: tuple[Path, ...] = ()) -> None:
    """W1's table (`table`) over the corpus's spectra (`query_spectra`), packed (`pack`); with `scored`, its
    `complement`."""
    from casmi.e2s.kgroups import FWD_V2
    from casmi.forward.score import load_model
    from casmi.spectra import SpectrumStore

    t = table(all_formulas)
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    spectra = SpectrumStore()
    q = query_spectra(t["qid"].unique(), readable_spectra(spectra, fwd_cfg.high_res_only))
    inputs = {"shortlist": e2s_eval.W1_SHORT, "served": e2s_eval.SERVED, "queries": e2s_eval.SPLIT_QUERIES}
    if scored:
        t = complement(t, q, list(scored))
        q = q.filter(pl.col("qid").is_in(t["qid"].unique().implode()))
        inputs |= {f"complement{i}": path / "table.parquet" for i, path in enumerate(scored)}
    pack(out, t, q, spectra, fwd_cfg, inputs, workers)


def panel_answers(panel: Path) -> pl.DataFrame:
    """(qid, molecule_id, key, formula, spectra): a series panel's answers keyed by its input's query ids, the
    numbering bench's pipeline and its score files use (`read_queries` over input/queries.parquet: the row index),
    joined by molecule_id. answers.parquet's own qid is another numbering (1,478 of Enveda's 2,000 differ) and is
    never joined on."""
    q = read_queries(panel / "input/queries.parquet").select(pl.col("qid").cast(pl.UInt32), "molecule_id", "spectra")
    a = pl.read_parquet(panel / "answers.parquet", columns=["molecule_id", "key", "formula"])
    out = q.join(a, on="molecule_id", how="left", validate="1:1", maintain_order="left")
    if out["key"].null_count():
        raise ValueError(f"{panel}: {out['key'].null_count()} input queries without an answer")
    return out


def panel_rows(shortlist: Path, answers: pl.DataFrame, workers: int = 8) -> pl.DataFrame:
    """A bench series panel's issued shortlist (qid, ik14: the key bench's score files join on, formula, smiles:
    every row of every query, all formulas), each row's metric key (`key`, from its SMILES as bench's reads take it:
    8% of the shortlist's ik14 differ; null where RDKit reads none) and is_true, its key against the query's answer
    (`panel_answers`)."""
    from casmi.eval.candidates import metric_keys

    t = pl.read_parquet(shortlist, columns=["qid", "ik14", "formula", "smiles"])
    t = t.join(metric_keys(t["smiles"].unique().to_list(), workers), on="smiles", how="left", validate="m:1",
               maintain_order="left")
    t = t.join(answers.select("qid", truth="key"), on="qid", how="left", validate="m:1", maintain_order="left")
    if t["truth"].null_count():
        raise ValueError(f"{shortlist}: a query the panel's input does not hold")
    return t.with_columns(is_true=(pl.col("key") == pl.col("truth")).fill_null(False)).drop("truth")


def build_panel(out: Path, shortlist: Path, panel: Path, workers: int = 8) -> None:
    """A bench series panel's issued shortlist (`panel_rows`) read through the panel's own input spectra
    (its store, not the corpus's), packed (`pack`). Every row is scored, all formulas, as the
    incumbents score them; reads restricted to the truth's formula are the report's."""
    answers = panel_answers(panel)
    pack_panel(out, panel_rows(shortlist, answers, workers), answers, panel, {"shortlist": shortlist}, workers)


def pack_panel(out: Path, t: pl.DataFrame, answers: pl.DataFrame, panel: Path, inputs: dict[str, Path],
               workers: int = 8) -> None:
    """`pack` the rows `t` of a series panel's queries, each query read through its readable input spectra."""
    from casmi.e2s.kgroups import FWD_V2
    from casmi.forward.score import load_model
    from casmi.spectra import SpectrumStore

    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    spectra = SpectrumStore(panel / "input/spectra_store")
    usable = readable_spectra(spectra, fwd_cfg.high_res_only)
    q = answers.filter(pl.col("qid").is_in(t["qid"].unique().implode()))
    q = q.select("qid", spectra=pl.Series([sorted(int(s) for s in sp if usable[s]) for sp in q["spectra"].to_list()],
                                          dtype=pl.List(pl.Int64)))
    pack(out, t, q, spectra, fwd_cfg, inputs | {"queries": panel / "input/queries.parquet",
                                                "answers": panel / "answers.parquet",
                                                "store": spectra.path / "meta.parquet"}, workers)


def roster_rows(roster, pop: str, answers: pl.DataFrame, sample: int, seed: int = 0) -> pl.DataFrame:
    """Per query of a panel population of the served roster (`casmi.roster.Roster`), the truth and `sample` other
    identity representatives of its formula drawn uniformly without replacement (all of them when fewer), seeded per
    query: qid (the panel input's, `answers`' numbering), ik14, key (the store's metric key), formula, smiles,
    is_true, roster_qid, isomer_row and n_formula (the formula's identities).

    A roster query is its panel input by its truth's key, which is unique among a panel's answers. The roster's
    `local` is not the input's qid: it numbers the panel's own answers.parquet, which orders queries differently.
    Refuses a roster truth that is no answer's key, an answer no roster truth is, and a (qid, ik14) twice."""
    store = roster.store
    parts = []
    for rq, formula in roster.queries(pop).sort("qid").select("qid", "formula").iter_rows():
        c = roster.catalogue(rq, "formula")
        if c.is_truth.sum() != 1:
            raise ValueError(f"roster query {rq}: {int(c.is_truth.sum())} truth rows in its formula's catalogue")
        rest = c.rows[~c.is_truth]
        if len(rest) > sample:
            rest = np.sort(np.random.default_rng([seed, rq]).choice(rest, sample, replace=False))
        rows = np.concatenate([c.rows[c.is_truth], rest])
        parts.append(pl.DataFrame({"roster_qid": np.full(len(rows), rq, np.uint32), "isomer_row": rows,
                                   "is_true": np.arange(len(rows)) == 0, "formula": formula,
                                   "n_formula": len(c.rows)}))
    t = pl.concat(parts)
    rows = t["isomer_row"].to_numpy()
    t = t.with_columns(ik14=pl.Series(store.ik14[rows].astype(str)), key=pl.Series(store.metric_keys(rows).astype(str)),
                       smiles=pl.Series(store.smiles(rows)))
    inputs = answers.select("key", qid=pl.col("qid").cast(pl.UInt32))
    if inputs["key"].is_duplicated().any():
        raise ValueError("the panel's answers repeat a key: a roster truth cannot name its input")
    truth = t.filter("is_true").select("roster_qid", "key").join(inputs, on="key", how="full", validate="1:1")
    if (bad := truth.filter(pl.col("qid").is_null() | pl.col("roster_qid").is_null())).height:
        raise ValueError(f"{bad.height} roster truths and panel answers do not pair by key "
                         f"(first: {bad.row(0, named=True)})")
    t = t.join(truth.select("roster_qid", "qid"), on="roster_qid", how="left", maintain_order="left")
    if t.select("qid", "ik14").is_duplicated().any():
        raise ValueError("a query's sampled rows repeat an ik14: the scores' (qid, ik14) key would not be unique")
    return t.select("qid", pl.exclude("qid"))


def build_roster_panel(out: Path, pop: str, panel: Path, sample: int, workers: int = 8) -> None:
    """A panel population's served-roster rows (`roster_rows`) read through the panel's own input spectra, packed
    (`pack`). Every row is its query's truth formula; the reads are the panel reads' `formula` read."""
    from casmi.roster import ROSTER, Roster

    answers = panel_answers(panel)
    t = roster_rows(Roster.open(), pop, answers, sample)
    pack_panel(out, t, answers, panel, {"roster": ROSTER / "queries.parquet", "roster_manifest": ROSTER / "manifest.json"},
               workers)


@dataclass
class Prepared:
    """A table ready to read (`prepare`): its rows `t` (no SMILES; their packed `row` and whether they are scored,
    `ok`), its queries `q`, each packed row's record as row `rows` of the molecule cache `mols` (each distinct SMILES
    once), the spectra packed from their store, and what `pack` records of it."""

    t: pl.DataFrame
    q: pl.DataFrame
    mols: object
    rows: np.ndarray
    spectra: PackedSpectra
    summary: dict


def prepare(t: pl.DataFrame, q: pl.DataFrame, spectra, fwd_cfg, workers: int = 8, log=print) -> Prepared:
    """`t`'s rows (with their SMILES) and `q`'s queries made ready to read, with nothing written: each distinct
    SMILES's record located in the shared molecule cache (`kgroups.records`, featurised into it where absent) and
    the queries' spectra packed from their store `spectra` (fwd-v2's peak cut and intensity power, `fwd_cfg`)."""
    from casmi.e2s.kgroups import records
    from casmi.molstore import MolStore, mol_cache

    log(f"{t.height} rows of {t['qid'].n_unique()} queries; {q.filter(pl.col('spectra').list.len() == 0).height} "
        "queries without a usable spectrum")
    smiles = t["smiles"].unique(maintain_order=True)
    order = smiles.to_frame().with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))
    located = order.join(records(smiles, workers, log), on="smiles", how="left", maintain_order="left")
    mols = MolStore(mol_cache())  # opened after `records`, so its view covers what they appended
    rows = located["idx"].to_numpy().astype(np.int64)
    has_record = np.asarray(mols.status)[rows] != UNSCORED
    t = t.join(order, on="smiles", how="left", maintain_order="left").drop("smiles")
    n_spectra = t.select("qid").join(q.select("qid", n=pl.col("spectra").list.len()), on="qid", how="left",
                                     maintain_order="left")["n"].fill_null(0).to_numpy()
    scored = has_record[t["row"].to_numpy()] & (n_spectra > 0)
    t = t.with_columns(ok=pl.Series(scored))
    ids = np.unique(np.concatenate([np.asarray(s, np.int64) for s in q["spectra"].to_list()]))
    packed = PackedSpectra.build(spectra, ids, max_peaks=fwd_cfg.max_peaks, power=fwd_cfg.intensity_power)
    summary = {"rows": t.height, "queries": t["qid"].n_unique(),
               "truths": int(t["is_true"].sum()) if "is_true" in t.columns else None,  # a table without truths
               "scored_rows": int(t["ok"].sum()), "records": len(smiles), "records_missing": int((~has_record).sum()),
               "queries_without_spectra": q.filter(pl.col("spectra").list.len() == 0)["qid"].to_list(),
               "spectra": len(ids), "spectra_per_query": float(q["spectra"].list.len().mean()),
               "instances": int(n_spectra[scored].sum()), "store": str(spectra.path)}
    return Prepared(t, q, mols, rows, packed, summary)


def pack(out: Path, t: pl.DataFrame, q: pl.DataFrame, spectra, fwd_cfg, inputs: dict[str, Path], workers: int = 8) -> None:
    """The table (`table.parquet`: the rows `t` (with their SMILES), their store `row` and whether they are scored,
    `ok`), the queries' spectra (`queries.parquet`: `q`), the rows' records packed (`packed/`, `kpack.pack_store`:
    each distinct SMILES once) and the spectra packed from their store `spectra` (`spectra/`, fwd-v2's peak cut and
    intensity power (`fwd_cfg`), as ksel packs S1's; build.json records the store, whose raw peak counts the reads
    take, and each of `inputs`' digests): `prepare`'s table, written. A read that needs no copy of the records
    reads `prepare`'s straight from the cache (`kpack.GatheredStore`, `casmi.omni.serve`)."""
    from casmi.e2s.kpack import pack_store
    from casmi.receipt import file_digest

    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    out.mkdir(parents=True, exist_ok=True)
    p = prepare(t, q, spectra, fwd_cfg, workers, log)
    pack_store([(p.mols, int(i)) for i in p.rows], out / "packed")
    log("packed")
    p.t.write_parquet(out / "table.parquet")
    p.q.write_parquet(out / "queries.parquet")
    p.spectra.save(out / "spectra")
    summary = p.summary | {"inputs": {k: file_digest(f) for k, f in inputs.items()}, "seconds": time.monotonic() - t0}
    (out / "build.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps(summary))


# ---------------------------------------------------------------------------------------------------- degrade


class DegradedSpectra:
    """A spectrum store as an acquisition with a higher detection floor or a peak cap would have recorded it: each
    spectrum's peaks at or above `floor` times its base peak's intensity (`floor`), then its `cap` strongest (`cap`),
    in m/z order. Every other attribute is the store's. What a model reads of such a spectrum is the peaks left; its
    raw count (`raw_peaks`) is theirs too, so a spectrum the floor or cap thins is not marked cut by it."""

    def __init__(self, store, floor: float | None = None, cap: int | None = None):
        if floor is not None and not 0 < floor < 1:
            raise ValueError(f"floor {floor}: a fraction of the base peak in (0, 1)")
        if cap is not None and cap < 1:
            raise ValueError(f"cap {cap}: at least one peak")
        self.store, self.floor, self.cap = store, floor, cap

    def __getattr__(self, name):
        return getattr(self.store, name)

    def peaks(self, s: int) -> tuple[np.ndarray, np.ndarray]:
        mz, it = self.store.peaks(int(s))
        keep = np.ones(len(it), bool)
        if self.floor is not None and len(it):
            keep &= it >= self.floor * it.max()
        if self.cap is not None and keep.sum() > self.cap:
            idx = np.flatnonzero(keep)
            keep[:] = False
            keep[idx[np.argsort(-it[idx], kind="stable")[: self.cap]]] = True
        return mz[keep], it[keep]

    def raw_peaks(self, ids: np.ndarray) -> np.ndarray:
        """Per store spectrum its peak count as recorded (`omni.data.store_peak_counts`' rule: a store holding a
        spectrum at its 512-peak limit does not know the count past it, written 513), for `ids` after the floor and
        cap. A cap below the limit is the whole recording: its count is exact."""
        from casmi.data.corpus import MAX_PEAKS

        n = np.diff(np.asarray(self.store.peak_off)).astype(np.int32)
        clipped = n == MAX_PEAKS
        for s in ids:
            n[s] = len(self.peaks(int(s))[0])
        return np.where(clipped & (n == MAX_PEAKS), MAX_PEAKS + 1, n).astype(np.int32)


def degrade(src: Path, out: Path, floor: float | None = None, cap: int | None = None) -> dict:
    """A build (`src`: its rows, queries and records, linked) read through its spectra as `DegradedSpectra` records
    them: the spectra packed again from the source store under the floor and cap (fwd-v2's own peak cut and power
    after them), their raw counts in raw_peaks.npy (which `score` reads in place of the store's), and the edges left
    to `score`'s count, since a dropped peak takes its edges with it. Inference only: what a scorer trained on the
    store's spectra loses when an acquisition records fewer of the weak peaks."""
    from casmi.e2s.kgroups import FWD_V2
    from casmi.forward.score import load_model
    from casmi.spectra import CORPUS, SpectrumStore

    if floor is None and cap is None:
        raise ValueError("a degraded build takes a floor, a cap or both")
    if out.exists():
        raise FileExistsError(f"{out}: a degraded build is written once")
    built = json.loads((src / "build.json").read_text())
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    store = SpectrumStore(Path(built["store"]) if built.get("store") else CORPUS / "spectra_store")
    source = PackedSpectra.load(src / "spectra")
    ids = np.flatnonzero(np.asarray(source.kept))
    view = DegradedSpectra(store, floor, cap)
    out.mkdir(parents=True)
    for name in ("table.parquet", "queries.parquet", "packed"):
        (out / name).symlink_to((src / name).resolve())
    PackedSpectra.build(view, ids, max_peaks=fwd_cfg.max_peaks, power=fwd_cfg.intensity_power).save(out / "spectra")
    raw = view.raw_peaks(ids)
    np.save(out / "raw_peaks.npy", raw)
    before, after = np.diff(np.asarray(source.off))[ids], np.diff(np.load(out / "spectra/off.npy"))[ids]
    summary = built | {"degraded": {"source": str(src.resolve()), "floor": floor, "cap": cap,
                                    "peaks_read": {"before": float(before.mean()), "after": float(after.mean())},
                                    "spectra_thinned": int((after < before).sum()), "spectra": len(ids),
                                    "spectra_emptied": int((after == 0).sum())}}
    (out / "build.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary["degraded"]


# ------------------------------------------------------------------------------------------------------ score


def read_cells(t: pl.DataFrame, q: pl.DataFrame) -> odata.QueryCells:
    """The table's scored rows as per-query cells (`data.QueryCells`): a cell per row (its id the row's table
    index), its store row against every spectrum of its query (queries numbered in `q`'s order)."""
    terms = (t.with_row_index("cell").filter("ok").select("cell", "qid", "row")
             .join(q.with_row_index("query"), on="qid").explode("spectra", empty_as_null=False))
    return odata.QueryCells.of_terms(terms["cell"].to_numpy(), terms["query"].to_numpy(), terms["row"].to_numpy(),
                                     terms["spectra"].to_numpy())


class TableReader(otrain.QueryLayout):
    """Candidate tables' read sets (each `read_cells` in a `data.QueryReadSet` of `cfg.cands` columns, under its
    table's name) read as the training reads are (`train.QueryLayout`: one unit shape at `eval_pairs` over every set,
    `read_shapes` graphs by fragment chunks), under one autocast dtype a network (`graphs`). One shape family over all
    the tables, so a network compiles and captures once for them all: a degraded build's spectra are its source's
    with fewer peaks, so its batches fit its source's shapes. `hits`: the widest window any table counted; `tables`:
    per set name its read set, edges and raw peak counts. Call it with a set's name for the score of each of its cell
    ids (NaN for ids it does not read; R_list added per query with R's list term), the overflow count and R_list's
    diagnostic per query (`readout.ListReads`; None without the list term).

    `family` (`casmi.omni.shapes`): the tables read in its shapes, grown where they need more (`QueryLayout._fit`),
    and at its window rows if wider; the grown family is `self.family`. `tables` may then be replaced (`retable`):
    the next tables read under the graphs already compiled for the shapes they share."""

    def __init__(self, cfg: otrain.OConfig, hits: int, device,
                 tables: dict[str, tuple[odata.QueryReadSet, Path, np.ndarray | None]],
                 family: oshapes.ShapeFamily | None = None):
        self.cfg, self.device = cfg, device
        self.retable(tables, hits, family)

    def retable(self, tables: dict[str, tuple[odata.QueryReadSet, Path, np.ndarray | None]], hits: int,
                family: oshapes.ShapeFamily | None = None) -> None:
        """Read `tables` (`__init__`'s) from now on, their read sets fitted afresh (under `family`, if any); the
        graphs held for shapes they keep are reused on the next `graphs` call."""
        # The read's window rows in their size class, as the graphs compile them (`gpumatch.RaggedModel`), and under a
        # family its widest yet.
        self.hits = max(oshapes.read_hits(hits), 0 if family is None else family.hits)
        # Read shapes carry raw peak counts for the kinetics emission (its cut flag) and for Q (`QueryReader`'s).
        carry = self.cfg.emission == "kinetics" or self.cfg.query
        self.raw_peaks = {n: raw for n, (_, _, raw) in tables.items()} if carry else None
        self.qsets = {n: rs for n, (rs, _, _) in tables.items()}
        self.cts = {n: CostTables(rs.store, rs.spectra, edges) for n, (rs, edges, _) in tables.items()}
        self._fit(self.cfg, family)
        self.family = replace(self.family, hits=self.hits)
        # The last tables' graphs and collators index the last ladder: none is read until `graphs` binds the new one.
        self.amp = self.fp32 = self.qcollate = None

    def release(self) -> None:
        """Drops the tables (their read sets, cost tables, raw peak counts and collators), keeping the family and
        the graphs held for its shapes: a held reader between calls pins no call's records (`OmniServer`'s table
        is GiBs), and the next `retable` binds new ones."""
        self.qsets, self.cts, self.raw_peaks = {}, {}, None
        self.amp = self.fp32 = self.qcollate = None

    def raw_peaks_of(self, name: str) -> np.ndarray | None:
        return None if self.raw_peaks is None else self.raw_peaks[name]

    def graphs(self, net: OmniModel, pool, amp: torch.dtype) -> None:
        """`net`'s read graphs at autocast `amp` (a `Read`'s: fp16 by default; float32 a reference read),
        replacing the last network's."""
        self.amp_dtype = amp
        super().graphs(net, pool)

    @torch.no_grad()
    def __call__(self, name: str) -> dict:
        """`train.QueryLayout._run_q`'s result over read set `name`."""
        return self._run_q(name, self.amp)


def channels(t: pl.DataFrame, i_cell: np.ndarray, r: dict) -> pl.DataFrame:
    """Per table row (qid, ik14) the score and its parts, for readouts that learn over them: `ll` the rho-weighted
    log-likelihood summed over the query's spectra, `r_cell` and `r_list` R's two terms (score = ll + r_cell +
    r_list), `prior` the network's structure prior of the row's molecule (not in the score: the decision rule adds
    it), and per spectrum the unweighted log-likelihood's max, mean and min over the query's spectra and their count.
    Null where the row is unscored. `i_cell`: the read set's cell per instance (`QueryReadSet.i_cell`)."""
    n = t.height
    pad = lambda x: np.concatenate([x, np.full(n - len(x), np.nan)])  # noqa: E731  (ids past the last read cell)
    score, r_cell, r_list = pad(r["score"]), pad(r["r_cell"]), pad(r["r_list"])
    per = (pl.DataFrame({"cell": i_cell[: len(r["ll"])], "x": r["ll"].astype(np.float64)})
           .group_by("cell").agg(spec_max=pl.col("x").max(), spec_mean=pl.col("x").mean(), spec_min=pl.col("x").min(),
                                 n_spec=pl.len()))
    prior = pl.DataFrame({"row": np.fromiter(r["prior"], np.int64, len(r["prior"])),
                          "prior": np.fromiter(r["prior"].values(), np.float64, len(r["prior"]))})
    out = (t.select(*KEYS, "row", "ok").with_row_index("cell")
           .with_columns(score=score, ll=score - r_cell - r_list, r_cell=r_cell, r_list=r_list)
           .join(per.with_columns(pl.col("cell").cast(pl.UInt32)), on="cell", how="left", maintain_order="left")
           .join(prior, on="row", how="left", maintain_order="left"))
    return (out.with_columns(pl.when("ok").then(pl.col("prior")).alias("prior"))
            .select(*KEYS, "score", "ll", "r_cell", "r_list", "prior", "spec_max", "spec_mean", "spec_min", "n_spec")
            .with_columns(pl.selectors.float().fill_nan(None)))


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


def kinetics_config(kin: Path) -> otrain.OConfig:
    saved = torch.load(kin, map_location="cpu", mmap=True, weights_only=False)
    neutral = saved.get("config", {}).get("neutral_domain", False)
    if not isinstance(neutral, bool):
        raise ValueError(f"{kin}: invalid kinetic precursor acquisition route")
    model = saved["model_config"]
    defaults = ForwardConfig()
    sizes = {k: model[k] for k in ("d_model", "n_layers", "n_heads", "d_pair", "attn_pool_heads")
             if k in model and model[k] != getattr(defaults, k)}
    return otrain.OConfig(**otrain.LADDER[KIN_NETWORK] | {"ladder": KIN_NETWORK, "init": str(kin),
                                                         "neutral_domain": neutral} | sizes)


def network_config(ckpt: Path | None, kin: Path | None) -> otrain.OConfig:
    """`network`'s config alone, with no network built (an omni checkpoint is memory-mapped, its weights unread)."""
    if (ckpt is None) == (kin is None):
        raise ValueError("an omni checkpoint or a rung 2 one")
    if ckpt is not None:
        return run_config(torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["config"])
    return kinetics_config(kin)


def network(ckpt: Path | None, kin: Path | None) -> tuple[otrain.OConfig, OmniModel, dict]:
    """The network to read and its config: an omni run's checkpoint (its weights under its run's config), or a
    rung 2 kinetics checkpoint loaded as `KIN_NETWORK` loads it (`train.load_kinetics`); and what was loaded. An
    omni checkpoint is read from itself alone: its network is rebuilt from the configs it recorded (`model_config`,
    `omni`: the trunk's and the network's, the adduct vocabulary included), so a copy of it reads anywhere, with no
    fwd-v2 checkpoint or corpus beside it (the kernel's serve call)."""
    if (ckpt is None) == (kin is None):
        raise ValueError("an omni checkpoint or a rung 2 one")
    if ckpt is not None:
        ck = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
        if ck.get("weights") != "ema" or "ladder" not in ck.get("config", {}):
            raise ValueError(f"{ckpt}: not an omni run's averaged weights (`train`'s ema_<step>.pt)")
        cfg = run_config(ck["config"])
        tuples = lambda d: {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}  # noqa: E731 (JSON lists)
        net = OmniModel(OmniConfig(model=ForwardConfig(**tuples(ck["model_config"])), **tuples(ck["omni"])))
        net.load_state_dict(ck["model"])
        return cfg, net, {"ckpt": str(ckpt), "step": ck["step"], "ladder": cfg.ladder}
    from casmi.forward.score import load_model

    cfg = kinetics_config(kin)
    _, tcfg = load_model(Path(cfg.fwd), torch.device("cpu"))
    model_cfg = cfg.model(tcfg.model)
    net = OmniModel(cfg.omni(model_cfg, otrain.kinetics_adducts(cfg, model_cfg)))
    return cfg, net, otrain.load_kinetics(net, kin) | {"read_as": KIN_NETWORK}


def count(out: Path, cfg: otrain.OConfig, adducts: tuple[str, ...], keys: np.ndarray, log,
          base: Path | None = None, family: list | None = None) -> dict:
    """The edges of every (row, spectrum) the table reads (`edges.npz`), under the kinetics emission's isotope rows
    over the network's adduct vocabulary `adducts` (`train.isotope_counter`), counted once for every network that
    reads it. A count is reused only under the basis it records (`count_basis`): the build it counted and the rows
    it counted under; any other is redone (a rebuilt table in the same directory, another vocabulary). `base`: a
    kinetics count over the same store rows and spectra pack at the same window cap (build.json's "edges_base"),
    whose instances are taken from it rather than counted again, when it counted under the same vocabulary (a base
    counts under the corpus's). Its every check before the GPU is `count_plan`'s. `family`: a one-item list holding
    a `casmi.omni.shapes.ShapeFamily`, counted in its count shape (`shapes.fit_count`) and replaced by the family that
    holds this count's."""
    plan = count_plan(out, cfg, adducts, keys, base)
    if plan.reuse:
        return json.loads((out / "count.json").read_text())
    edges, widest, res = plan.edges, plan.widest, {"instances": len(keys)}
    if plan.from_base:
        res |= {"base": str(base), "from_base": plan.from_base}
        log(f"{plan.from_base} of {len(keys)} instances from {base}")
    missing = plan.missing
    if missing.any():
        part = out / "edges_new.npz"
        fit = None
        if family is not None:
            def fit(costs):
                family[0], shape = oshapes.fit_count(family[0], costs, cfg)
                return shape
        res["count"] = count_universe(PackedStore(out / "packed"), PackedSpectra.load(out / "spectra"),
                                      keys[missing], replace(cfg, count_hits=COUNT_HITS), part, log,
                                      otrain.isotope_counter(torch.device("cuda"), adducts), fit,
                                      allow_wider_hits=True)
        new = np.load(part)
        edges[missing] = new["edges"]
        widest = max(widest, int(new["widest"]))
    eff_hits = max(int(COUNT_HITS), int(widest))
    np.savez(out / "edges.npz", keys=keys, edges=edges, widest=np.int64(widest), hits=np.int64(eff_hits))
    if missing.any():
        part.unlink()
    # count.json is written last: a count it does not record is redone.
    (out / "count.json").write_text(json.dumps(res | {"widest": widest, "basis": count_basis(out, adducts)}, indent=1) + "\n")
    return json.loads((out / "count.json").read_text())


def load_table(out: Path, *, raw_spectra_store: Path | None = None) -> tuple | pl.DataFrame:
    """A built table's read inputs (`pack`'s output): (table, cells, queries, store, spectra, raw peak counts, edge
    count base or None); the table alone when it has no cell to read. Refuses a table built over other row ids."""
    t, queries = pl.read_parquet(out / "table.parquet"), pl.read_parquet(out / "queries.parquet")
    build = json.loads((out / "build.json").read_text())
    if build.get("rows_id") != rows_id(out / "packed"):
        raise ValueError(f"{out} was built over other row ids of its store: re-row it (`mine reorder --tables`) "
                         "or rebuild it")
    cells = read_cells(t, queries)
    if not len(cells.cell):
        return t
    store, spectra = PackedStore(out / "packed"), PackedSpectra.load(out / "spectra")
    # The store the spectra were packed from (builds before build.json recorded it: the corpus's).
    source = build.get("store")
    if raw_spectra_store is None and source:
        raw_spectra_store = Path(source)
    degraded = out / "raw_peaks.npy"  # a degraded build's (`degrade`): the counts its acquisition recorded
    raw = np.load(degraded) if degraded.exists() else odata.store_peak_counts(spectra, raw_spectra_store)
    base = build.get("edges_base")
    return t, cells, queries, store, spectra, raw, Path(base) if base else None


@dataclass
class CountPlan:
    """What `count` does for a table's instances (`count_plan`): reuse its count, or count the `missing` ones on the
    GPU into `edges`, which holds what a base gave (`from_base` of them, its `widest`)."""
    reuse: bool
    instances: int
    missing: np.ndarray | None = None
    edges: np.ndarray | None = None
    widest: int = 0
    from_base: int = 0

    def summary(self) -> dict:
        return {"instances": self.instances, "reuse": self.reuse} | (
            {} if self.reuse else {"from_base": self.from_base, "to_count": int(self.missing.sum())})


def count_plan(out: Path, cfg: otrain.OConfig, adducts: tuple[str, ...], keys: np.ndarray,
               base: Path | None = None) -> CountPlan:
    """`count`'s every step and check before the GPU, on the host (`score --check` stops here): a count whose
    count.json records this basis (`count_basis`) is reused, and must hold exactly `keys`, the read set's instances
    (22957 failed on that after 9.7 h queued, 2026-11-22); otherwise what a base gives is taken from it and the rest
    is left to count."""
    if cfg.emission != "kinetics":
        raise ValueError("the table's edges are counted under the kinetics emission's rows")
    done = out / "count.json"
    if done.exists() and json.loads(done.read_text()).get("basis") == count_basis(out, adducts):
        check_counted(out, keys)
        return CountPlan(True, len(keys))
    edges, widest, missing = np.zeros(len(keys), np.int64), 0, np.ones(len(keys), bool)
    # A base counted under another vocabulary than the network's (bases count under the corpus's) is not used.
    if base is not None and tuple(adducts) == tuple(otrain.corpus_adducts()):
        have = np.load(base)
        assert int(have["hits"]) == COUNT_HITS, f"{base} was counted at another window cap"
        pos = np.minimum(np.searchsorted(have["keys"], keys), len(have["keys"]) - 1)
        missing = have["keys"][pos] != keys
        edges[~missing] = have["edges"][pos[~missing]]
        widest = int(have["widest"])
    return CountPlan(False, len(keys), missing, edges, widest, int((~missing).sum()))


def check_counted(out: Path, keys: np.ndarray) -> None:
    """`out`'s edges.npz counts exactly `keys`, the instances its read set reads."""
    path = out / "edges.npz"
    assert np.array_equal(np.load(path)["keys"], keys), f"{path} counts other instances than the table's: rebuild it"


def count_basis(out: Path, adducts: tuple[str, ...]) -> dict:
    """What a table's edge count depends on beyond its instances: its build (`build.json`, rewritten by every
    `pack`: the inputs' digests and the spectrum store), the adduct vocabulary its isotope rows span and the hit
    cap it counts to."""
    return {"build": hashlib.sha256((out / "build.json").read_bytes()).hexdigest(), "adducts": list(adducts),
            "count_hits": COUNT_HITS}


@dataclass(frozen=True)
class Read:
    """One read `score` makes: its scores' name, its network (an omni run's ema_<step>.pt; with `kin`, a rung 2
    kinetics checkpoint read as `KIN_NETWORK`) and its autocast dtype (fp16 by default, the serving precision; bf16
    as training reads; float32 a reference read, IEEE fp32 matmuls required)."""

    name: str
    path: Path
    kin: bool = False
    amp: torch.dtype = torch.float16

    @classmethod
    def parse(cls, spec: str) -> Read:
        """NAME=PATH (an omni checkpoint) or NAME=kin:PATH, either optionally ending @bf16, @fp16 or @fp32."""
        name, sep, rest = spec.partition("=")
        if not sep or not name:
            raise ValueError(f"a read is NAME=PATH or NAME=kin:PATH, optionally @PRECISION: not {spec!r}")
        head, at, precision = rest.rpartition("@")
        amp = PRECISIONS.get(precision) if at else None
        if amp is not None:  # an "@" that ends in no precision is the path's own
            rest = head
        else:
            amp = torch.float16
        if not rest:
            raise ValueError(f"{spec!r}: no checkpoint path")
        kin = rest.startswith("kin:")
        return cls(name, Path(rest.removeprefix("kin:")), kin, amp)


# What a read never sees of a run's config: its training schedule, losses, kills, culls and bookkeeping. Networks whose
# configs differ in these alone read under one reader and one compile (`graph_key`). Only listed fields are ignored:
# a difference anywhere else, a new field included, costs a compile and never a wrong read. The tests read under a
# config that raises on every listed field (`test_omni_evaluate.guarded`).
UNREAD = frozenset({
    "steps", "nll_pairs", "rank_pairs", "phase_b", "read_every", "full_read_every", "diag_every", "log_every", "seed",
    "lambdas", "kill_wait", "kill_wait_steps", "kill_nll", "kill_nll_after", "kill_donor", "nll_tol", "run_dir",
    "resume", "ladder", "checkpoint_every", "stop_after", "qce_weight", "gauge_weight", "gauge_share", "cond_dropout", "drop_domain",
    "init", "warm_lr_mult", "warm_lr_warmup", "fast_params", "fast_lr_mult", "schedule", "decay_share", "cull",
    "cull_after", "cull_se", "cull_gain", "cull_trend_se", "cull_reads", "kg_reads", "unit_epochs", "read_epochs",
    "cull_epochs", "unit_donors", "donor_readout_weight", "blocker_readout_weight"})


def graph_key(cfg: otrain.OConfig, net: OmniModel) -> str:
    """What `cfg`'s reader and `net`'s read graphs are a function of: the run config but `UNREAD`, and the network's
    own (`OmniConfig`). Equal keys read under one compile (`load_in_place`)."""
    run = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name not in UNREAD}
    own = {f.name: getattr(net.cfg, f.name) for f in fields(net.cfg)}
    return json.dumps({"run": run, "net": own}, sort_keys=True, default=str)


def load_in_place(net: OmniModel, other: OmniModel) -> None:
    """`other`'s weights written into `net`'s own tensors, which captured graphs read where they lie: `net` then
    reads as `other` under the graphs compiled for it. Both must be one structure (`graph_key`: equal keys)."""
    if net.cfg != other.cfg:
        raise ValueError("another network structure: it reads under graphs of its own")
    with torch.no_grad():
        net.load_state_dict(other.state_dict())


def read_order(family: list[tuple], reads: list[Read]) -> list[tuple[tuple, Read, bool]]:
    """A family's reads (`score`; members `(path, kin, cfg, net, record)`) in the order its one reader reads them:
    by precision, so each precision is captured once (stably: within one, members and their reads as given), each
    with its member and whether the graphs are captured before it (the first read of its precision)."""
    todo = sorted(((m, r) for m in family for r in reads if (r.path, r.kin) == m[:2]), key=lambda mr: str(mr[1].amp))
    return [(m, r, i == 0 or r.amp != todo[i - 1][1].amp) for i, (m, r) in enumerate(todo)]


def score(outs: list[Path], reads: list[Read], without_inverse: bool = False, check: bool = False,
          shapes: Path | bool = False) -> dict | None:
    """Per table of `outs` and read of `reads`, `<out>/scores/<name>.parquet` (qid, ik14, score; null where unscored),
    its channels (`channels`) and `<name>.json`. Networks of one `graph_key` (checkpoints of one run, or runs
    differing in their training alone) share one reader, fitted once over every table (`TableReader`: one shape
    family), and one compile and capture a precision: each member is loaded into the first's tensors in turn
    (`load_in_place`) and every table read under them. `without_inverse`: each read again with J's output zeroed (the
    captured graphs read the weights where they lie), as `<name>-noJ`: J's share of the score, the rest of the
    network as training J left it; the weights are restored after. A table without a cell to read (no `ok` row with
    a spectrum: a cut whose source scored none of its queries, 2026-11-21's recond w1-fix) is left out of the
    reader, which has no shape to fit to it, with a warning, and its every read written unscored (`write_unscored`).
    Every network is built on the host before the first is read (each family's first copied to the GPU), so host
    memory holds all of them at once: a score over many checkpoints of a large network is bounded by that. A read's
    `seconds.setup` is paid once, on its first table read: its network's build on the member's first read, and the
    family's reader fit and counts on the family's first.

    `shapes`: the shape family file the reads and counts take their shapes from and grow (`casmi.omni.shapes`; True:
    its default path under the cache; False, the default: none, each family fitted to its tables alone, so a
    recorded score rereads bit for bit). Under a family a read's layout (its batches, `layout`) depends on the tables
    read before it in that family, not on its tables alone; its scores do not, beyond the precision's rounding: a
    family is for a reader that reads many tables in turn (`casmi.omni.serve`), opt-in here.

    `check`: every check the read makes before it reads, on the host, touching no GPU and writing nothing: the
    reads' names, each table's rows against its store and its cells, every network's checkpoint built (its keys and
    shapes), J where `without_inverse` drops it, R's list term against partial tables, and per family and table the
    edge count `count` would use (`count_plan`: a reused count must hold exactly the read set's instances, the
    check 22957 failed on after 9.7 h queued, 2026-11-22). Returns the plan per family and table."""
    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    device = torch.device("cuda")
    names = [n for r in reads for n in (r.name, *((f"{r.name}-noJ",) if without_inverse else ()))]
    if len(set(names)) < len(names):
        raise ValueError(f"two reads share a name (with --without-inverse, -noJ included): {names}")
    if any(r.amp == torch.float32 for r in reads) and not check:
        require_fp32_matmul(device)
    if not check:
        otrain._Bypasses.installed()  # before any compile
    tables, unread = {}, {}
    for out in outs:
        got = load_table(out)
        if isinstance(got, pl.DataFrame):
            print(f"warning: {out} has no cell to read ({int(got['ok'].sum())} of {got.height} rows ok): its reads are "
                  "written unscored", flush=True)
            unread[out] = got
        else:
            tables[out] = got
    networks = list(dict.fromkeys((r.path, r.kin) for r in reads))
    # Before any read, so no network's scores are written beside a refusal.
    partial = [o for o in outs if any(k.startswith("complement") for k in json.loads((o / "build.json").read_text()).get("inputs", {}))]
    listed = [p for p, k in networks if network_config(None if k else p, p if k else None).readout_list]
    if partial and listed:
        raise ValueError(f"{partial} complete other tables' rows: R's list term of {listed} would read partial lists")
    # Every network built (on the host) before anything is paid, and grouped by the graphs it reads under.
    families: dict[str, list] = {}
    built = {}  # seconds each network's build took, recorded on its first read
    for path, kin in networks:
        b0 = time.monotonic()
        cfg, net, record = network(None if kin else path, path if kin else None)
        built[path, kin] = time.monotonic() - b0
        if without_inverse and net.inverse is None:
            raise ValueError(f"{path}: its network has no J to drop")
        families.setdefault(graph_key(cfg, net), []).append((path, kin, cfg, net, record))
    if check:
        plan, keys = {}, {}
        for family in families.values():
            first, _, cfg, net, _ = family[0]
            for out, (_, cells, _, store, spectra, _, base) in tables.items():
                if out not in keys:  # every cell against its query's spectra: the same under any unit width
                    rs = odata.QueryReadSet(str(out), store, spectra, cells, cfg.cands)
                    keys[out] = np.unique(keys_of(rs.i_mol, rs.i_spec))
                plan[f"{first} | {out}"] = count_plan(out, cfg, net.cfg.adducts, keys[out], base).summary()
        plan |= {f"unread | {out}": "no cell to read: written unscored" for out in unread}
        log(f"check passed: {len(networks)} networks under {len(families)} compiles, {len(tables)} tables to read")
        for k, v in plan.items():
            log(f"  {k}: {v}")
        return plan
    together = [str(o) for o in outs]
    members = {m[:2]: m for f in families.values() for m in f}
    for read in reads:
        _, _, cfg, _, record = members[read.path, read.kin]
        for out, t in unread.items():
            for drop in (False, True) if without_inverse else (False,):
                name = f"{read.name}-noJ" if drop else read.name
                write_unscored(out, name, t, cfg, record | ({"inverse_dropped": True} if drop else {}), read.amp,
                               together, log)
    if not tables:
        return
    log(f"{len(networks)} networks under {len(families)} compiles")
    handle = torch.cuda.graph_pool_handle()
    for family in families.values():
        n0 = time.monotonic()
        first, _, cfg, net, _ = family[0]
        net = copy.deepcopy(net).to(device)  # the members stay on the host, each loaded into it in turn
        sets, counted = {}, {}
        file = None if shapes is True else shapes
        held = [oshapes.load(cfg, file)] if shapes is not False else None
        loaded = None if held is None else held[0]
        for out, (_, cells, _, store, spectra, raw, base) in tables.items():
            rs = odata.QueryReadSet(str(out), store, spectra, cells, cfg.cands)
            counted[out] = count(out, cfg, net.cfg.adducts, np.unique(keys_of(rs.i_mol, rs.i_spec)), log, base, held)
            sets[str(out)] = (rs, out / "edges.npz", raw)
        hits = max(c["widest"] for c in counted.values())
        reader = TableReader(cfg, hits, device, sets, None if held is None else held[0])
        if held is not None and reader.family != loaded:
            oshapes.save(reader.family, file)
            log(f"shape family grown: {file or oshapes.path(reader.family.key)}")
        log(f"{first}: {sum(len(rs.cell) for rs, _, _ in sets.values())} cells in {len(sets)} tables; "
            f"layout {reader.layout}; {len(family)} networks")
        setup = time.monotonic() - n0
        # Each member's reads, by precision (one capture each), every member loaded in before its own.
        for (path, kin, own_cfg, own, record), read, capture in read_order(family, reads):
            torch.cuda.reset_peak_memory_stats(device)  # each read's own peak, not the process's so far
            graphs, compiled = 0.0, {}
            setup += built.pop((path, kin), 0.0)
            if capture:
                g0, c0 = time.monotonic(), otrain.compile_record()
                reader.graphs(net, lambda: handle, read.amp)
                otrain.prewarm(reader.warm_inputs())
                graphs, compiled = time.monotonic() - g0, otrain.compile_record(c0)
                log(f"{read.name}: graphs {graphs:.1f} s, compile {json.dumps(compiled)}")
            load_in_place(net, own)
            if path != first:
                record = record | {"graphs_of": str(first)}
            for drop in (False, True) if without_inverse else (False,):
                kept = None
                if drop:
                    kept = [p.detach().clone() for p in (net.inverse.out.weight, net.inverse.out.bias)]
                    with torch.no_grad():
                        net.inverse.out.weight.zero_()
                        net.inverse.out.bias.zero_()
                for out, (t, _, queries, *_) in tables.items():
                    r0 = time.monotonic()
                    r = reader(str(out))
                    seconds = {"setup": setup, "graphs": graphs, "read": time.monotonic() - r0,
                               "loader_wait": r["loader_wait_s"]}
                    name = f"{read.name}-noJ" if drop else read.name
                    write_read(out, name, t, queries, sets[str(out)][0], r, reader, own_cfg,
                               record | {"compile": compiled} | ({"inverse_dropped": True} if drop else {}),
                               counted[out], seconds, together, log)
                    graphs = setup = 0.0  # paid once, recorded on the first read under them
                    compiled = {}
                if kept is not None:
                    with torch.no_grad():
                        net.inverse.out.weight.copy_(kept[0])
                        net.inverse.out.bias.copy_(kept[1])
        del reader, net
        torch.cuda.empty_cache()


def write_read(out: Path, name: str, t: pl.DataFrame, queries: pl.DataFrame, rs: odata.QueryReadSet, r: dict,
               reader: TableReader, cfg: otrain.OConfig, record: dict, counted: dict, seconds: dict,
               together: list[str], log) -> None:
    """One table's read `r` as `score` records it under `name`."""
    assert r["over"] == 0, "a read batch overflowed"
    lists = r["lists"]
    s = _write_scores(out, name, t, rs.i_cell, r)
    res = _read_record(record, cfg, reader.amp_dtype, together) | {
        "cells": len(rs.cell), "scored": int(np.isfinite(s).sum()), "hits": counted["widest"],
        "reader_hits": reader.hits, "layout": reader.layout, "batches": len(rs.ends), "seconds": seconds,
        "peak_vram_gib": torch.cuda.max_memory_reserved(reader.device) / 2**30}
    if lists is not None:  # R_list's spread across each query's candidates, as read and shuffled; per query too
        res["lists"] = otrain.list_summary(lists)
        pl.DataFrame({"qid": queries["qid"].gather(lists[:, 0].astype(np.int64)), "cells": lists[:, 1].astype(np.int64),
                      "sd": lists[:, 2], "sd_shuffled": lists[:, 3]}).write_parquet(out / "scores" / f"{name}_lists.parquet")
    (out / "scores" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    log(f"{out} {name}: {json.dumps(res['seconds'], default=float)}")


def write_unscored(out: Path, name: str, t: pl.DataFrame, cfg: otrain.OConfig, record: dict, amp: torch.dtype,
                   together: list[str], log) -> None:
    """A table `score` has no cell to read in, recorded as `write_read` records a read: every row's score and
    channels null (the channels' schema a read's), and `<name>.json` with no cell, no batch and why."""
    _write_scores(out, name, t, np.zeros(0, np.int64), nothing_read())
    res = _read_record(record, cfg, amp, together) | {
        "cells": 0, "scored": 0, "batches": 0, "unread": "no ok row with a spectrum to read",
        "seconds": {"setup": 0.0, "graphs": 0.0, "read": 0.0, "loader_wait": 0.0}}
    (out / "scores" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    log(f"{out} {name}: unscored, no cell to read")


def nothing_read() -> dict:
    """A read of no cell, as `channels` takes a read (`TableReader`'s): every row of a table past its last cell."""
    nothing = np.zeros(0)
    return {"score": nothing, "r_cell": nothing, "r_list": nothing, "ll": nothing, "prior": {}}


def _write_scores(out: Path, name: str, t: pl.DataFrame, i_cell: np.ndarray, r: dict) -> np.ndarray:
    """A read's `<name>.parquet` and `<name>_channels.parquet` in `out`/scores; its score per table row."""
    (out / "scores").mkdir(exist_ok=True)
    # The score first, straight from the read, so the channels' post-processing cannot cost the GPU read.
    s = np.full(t.height, np.nan)
    s[: len(r["score"])] = r["score"]
    t.select(*KEYS).with_columns(score=pl.Series(s).fill_nan(None)).write_parquet(out / "scores" / f"{name}.parquet")
    channels(t, i_cell, r).write_parquet(out / "scores" / f"{name}_channels.parquet")
    return s


def _read_record(record: dict, cfg: otrain.OConfig, amp: torch.dtype, together: list[str]) -> dict:
    """What every `<name>.json` opens with: the network, its config's read-relevant fields, the precision and the
    tables read together."""
    return {"network": record, "config": {"ladder": cfg.ladder, "query": cfg.query, "readout": cfg.readout,
                                          "readout_list": cfg.readout_list, "inverse": cfg.inverse,
                                          "emission": cfg.emission, "cands": cfg.cands, "eval_pairs": cfg.eval_pairs},
            "precision": str(amp).removeprefix("torch."), "tables_read_together": together}


# ----------------------------------------------------------------------------------------------------- report


def within_formula(t: pl.DataFrame, scores: tuple[str, str] = ("score", "score_non_np")) -> pl.DataFrame:
    """`t` (qid, formula, `RANKS`, `scores`) with each (query, formula) group that has a scored row reordered
    (`casmi.fusion.reordered`): each of `RANKS` by its own of `scores` (W1's served score and its non-NP twin; a
    score without NP features has one order for both). Groups without a scored row are unchanged."""
    return reordered(t, RANKS, scores, GROUP)


def w1_view(cache: Path = OUT / "w1_view.parquet") -> tuple[pl.DataFrame, pl.DataFrame]:
    """W1 as served on the rows its metrics read (`casmi.rank.shortlist_view`; `casmi.e2s.evaluate.replacement`'s
    calls) with each shortlist row's formula, and the queries (qid, pool, cls, and what the weights read). The view
    is built from the 3 GB pool, stage 1 and served tables (about 9 GB resident) once, then read from `cache`, which
    records its inputs' digests beside it (`<cache>.json`) and is rebuilt when any differs."""
    from casmi.receipt import file_digest

    queries = read_queries(e2s_eval.SPLIT_QUERIES)
    inputs = {n: getattr(e2s_eval, n) for n in ("POOL", "STAGE1", "SERVED", "W1_SHORT")}
    digests = {n: file_digest(p) for n, p in inputs.items()} | {"top": e2s_eval.TOP}
    record = cache.with_suffix(".json")
    if cache.exists() and record.exists() and json.loads(record.read_text()) == digests:
        return pl.read_parquet(cache), queries
    w1 = _w1_view()
    tmp = cache.with_suffix(".tmp.parquet")
    w1.write_parquet(tmp)
    tmp.replace(cache)
    record.write_text(json.dumps(digests, indent=1) + "\n")
    return w1, queries


def _w1_view() -> pl.DataFrame:
    view, short, _ = shortlist_view(*stage2_shortlist(e2s_eval.POOL, e2s_eval.STAGE1, e2s_eval.TOP))
    served = pl.scan_parquet(e2s_eval.SERVED).select(*KEYS, *RANKS).join(view.lazy().select(KEYS), on=KEYS,
                                                                         how="semi").collect()
    w1 = e2s_eval.attach(view.drop(*RANKS), served)
    formula = pl.read_parquet(e2s_eval.W1_SHORT, columns=[*KEYS, "formula"])
    w1 = w1.join(formula, on=KEYS, how="left", maintain_order="left").with_columns(short=pl.Series(short))
    assert w1.filter("short")["formula"].null_count() == 0, "a shortlist row without its formula"
    return w1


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


def report(out: Path, names: list[str], reference: str | None, subset: pl.Series | None = None,
           with_headline: bool = True) -> dict:
    """Both readings of the named scores; with `subset` (qids), on those queries alone: the same-formula cells and
    pairs over their rows, the headline under the study weights recomputed over them (`casmi.eval.report.report`
    weighs the queries it is given), e.g. the queries no network trained on (`scripts/omni/w1_overlap.py`).
    Without `with_headline` the same-formula reading alone: the table and the scores (under 2 GB resident), not
    W1's view (`w1_view`, about 9 GB to build when its cache is stale)."""
    t = pl.read_parquet(out / "table.parquet")
    if subset is not None:
        t = t.filter(pl.col("qid").is_in(subset.cast(pl.UInt32).implode()))
    scores = {n: e2s_eval.read_scores(out / "scores" / f"{n}.parquet") for n in names}
    context = {c: t.select(*KEYS, score=pl.col(c).cast(pl.Float64), score_non_np=pl.col(c).cast(pl.Float64))
               for c in e2s_eval.REFERENCES["W1"]}
    result = {"same_formula": same_formula(t, scores, reference, context)}
    if not with_headline:
        return result
    w1, queries = w1_view()
    if subset is not None:
        queries = queries.filter(pl.col("qid").cast(pl.UInt32).is_in(subset.cast(pl.UInt32).implode()))
    return result | {"headline": headline(w1, queries, scores, reference, context)}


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
    h = result.get("headline", {"headline": {}, "paired": {}})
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
    ap.add_argument("stage", choices=("build", "degrade", "score", "report"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shortlist", type=Path, help="build: a bench series panel's issued shortlist (with --panel)")
    ap.add_argument("--panel", type=Path, help="build: the panel's input directory (input-v1: answers, input/)")
    ap.add_argument("--roster", choices=("enveda", "np"), help="build: the panel population's served-roster rows "
                    "(with --panel, instead of --shortlist)")
    ap.add_argument("--sample", type=int, default=127, help="build --roster: the other identities per query")
    ap.add_argument("--all-formulas", action="store_true",
                    help="build: every shortlist row, all formulas (with --out elsewhere than the default)")
    ap.add_argument("--complement", type=Path, action="append", default=[],
                    help="build --all-formulas: leave out the rows this table scores through the same spectra "
                         "(repeatable; their scores complete the read)")
    ap.add_argument("--source", type=Path, help="degrade: the build whose spectra --out reads degraded")
    ap.add_argument("--floor", type=float, help="degrade: drop peaks under this fraction of the base peak")
    ap.add_argument("--cap", type=int, help="degrade: keep each spectrum's strongest peaks, at most this many")
    ap.add_argument("--read", action="append", default=[], type=Read.parse,
                    help="score: NAME=PATH (an omni run's ema_<step>.pt) or NAME=kin:PATH (a rung 2 kinetics "
                         f"checkpoint, read as {KIN_NETWORK}), optionally @bf16, @fp16 or @fp32 (default the "
                         "device's autocast: bf16 where native, else fp16; fp32 a reference read); repeat for more")
    ap.add_argument("--table", action="append", type=Path, default=[],
                    help="score: a table to read (a build's directory; repeat for more, all read under one shape "
                         "family); default --out")
    ap.add_argument("--name", action="append", default=[], help="report: one per score")
    ap.add_argument("--without-inverse", action="store_true", help="score: also read with J zeroed, as <name>-noJ")
    ap.add_argument("--shapes", type=Path, nargs="?", const=True, default=False,
                    help="score: read under a shape family (`casmi.omni.shapes`): this file, or bare its default path "
                         "under the cache; default none, every read's shapes fitted to its tables alone")
    ap.add_argument("--check", action="store_true",
                    help="score: make every check the read makes before reading, on the host (no GPU, nothing "
                         "written), and exit: what `scripts/omni/snap_submit.py` runs before it queues a score")
    ap.add_argument("--reference", help="report: the name every other score is paired against")
    ap.add_argument("--self-check", action="store_true", help="report: W1 reordered by its own scores is W1")
    ap.add_argument("--queries", type=Path, help="report: a parquet whose qid column is the queries to read")
    ap.add_argument("--headline", action=argparse.BooleanOptionalAction, default=True,
                    help="report: also the headline (W1's view: about 9 GB resident to build when its cache is stale)")
    args = ap.parse_args()
    args.workers = compile_cache.pool_size(args.workers)
    start = time.monotonic()
    if args.stage == "build":
        if args.panel is not None and (args.shortlist is None) == (args.roster is None):
            ap.error("a panel build takes --shortlist or --roster")
        if args.panel is None and (args.shortlist is not None or args.roster is not None):
            ap.error("--shortlist and --roster build a panel: they take --panel")
        if args.panel is not None and args.out == OUT:
            ap.error("a panel build goes elsewhere than W1's table (--out)")
        if args.roster is not None:
            build_roster_panel(args.out, args.roster, args.panel, args.sample, args.workers)
        elif args.panel is not None:
            build_panel(args.out, args.shortlist, args.panel, args.workers)
        else:
            if args.all_formulas and args.out == OUT:
                ap.error("an all-formula table goes elsewhere than the truth-formula one (--out)")
            if args.complement and not args.all_formulas:
                ap.error("--complement completes an --all-formulas table")
            build(args.out, args.workers, args.all_formulas, tuple(args.complement))
    elif args.stage == "degrade":
        if args.source is None or args.out == OUT:
            ap.error("degrade reads --source into a new --out")
        print(json.dumps(degrade(args.source, args.out, args.floor, args.cap)))
    elif args.stage == "score":
        if not args.read:
            ap.error("score takes at least one --read")
        score(list(dict.fromkeys(args.table or [args.out])), args.read, args.without_inverse, args.check,
              args.shapes)
    elif args.self_check:
        result = self_check()
        print(json.dumps(result))
        (args.out / "self_check.json").write_text(json.dumps(result, indent=1) + "\n")
        if not result["ok"] or result["paired_max_abs"]:
            raise SystemExit("self-check failed")
    else:
        names = list(dict.fromkeys([*args.name, *([args.reference] if args.reference else [])]))
        subset = pl.read_parquet(args.queries, columns=["qid"])["qid"] if args.queries else None
        result = report(args.out, names, args.reference, subset, args.headline)
        show(result)
        result |= {"queries": str(args.queries) if args.queries else None, "seconds": time.monotonic() - start,
                   "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
        tag = (f"_{args.queries.stem}" if args.queries else "") + ("" if args.headline else "_same_formula")
        (args.out / f"report_{'_'.join(names)}{tag}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
