from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit
from torch import nn

from casmi.core import usage
from casmi.models.aligned.analog_store import AnalogStore
from casmi.models.aligned.pack import MAX_LEN, STRUCTURES, Acquired, WriterPack, _encode, _init_spell, _spell
from casmi.models.aligned.pack import OUT as PACK
from casmi.models.aligned.wdata import (
    Bucket,
    _acquired,
    _acquired_lossless,
    annotate,
    bucket_of,
    copy_peaks,
    copy_peaks_lossless,
    fill_analog_slots,
    no_aug,
)
from casmi.models.aligned.writer import (
    ABSENT,
    EVIDENCE,
    Writer,
    WriterConfig,
    config_of,
    context_fields,
    evidence_fields,
    teacher_sums,
    token_nll,
)
from casmi.core.chem import ELEMENT_MASSES
from casmi.nn.batchbuf import layout, views
from casmi.nn.cuda_graph import GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.models.denovo.tokens import Vocab
from casmi.core.device import amp_dtype, cuda_autocast, inference_autocast_dtype, require_fp32_matmul

CANDS = {"w1": PACK.parent / "cands_w1", "s1": PACK.parent / "cands_s1", "w1_all": PACK.parent / "cands_w1_all",
         "bucket": PACK.parent / "cands_bucket", "holdout": PACK.parent / "cands_holdout"}
KSEL = PACK.parents[1] / "e2s/ksel"
TABLE = PACK.parents[1] / "e2s/omni/w1/table.parquet"
RANDOM = {"w1": 2, "s1": 2, "w1_all": 0, "bucket": 0, "holdout": 0, "proposals": 0}
HOLDOUT_READ = ("holdout", "proposals")
BUCKET_DRAW = {("np", "C1"): None, ("np", "C2"): None, ("np", "C3"): None, ("pub", "C2"): 300, ("e180", "C2"): 150}
BUCKET_SEED = 0
SPELLING_RULES = 2
SPELL_CHUNK = 50_000
SLOTS = 64
SCORES = ("writer", "writer_canon", "writer_prior", "writer_pmi")


@dataclass(frozen=True)
class ScoreBucket:
    length: int
    rows: int

    def fields(self, c: WriterConfig) -> dict:
        return Bucket(self.length, SLOTS, 0).fields(c) | {"tokens": (np.uint8, (self.rows, self.length)),
                                                         "owner": (np.uint8, (self.rows,))}


BUCKETS = (ScoreBucket(56, 512), ScoreBucket(88, 320), ScoreBucket(MAX_LEN, 176))


@dataclass(frozen=True)
class ScoreShape:
    bucket: ScoreBucket
    config: WriterConfig

    def layout(self):
        return layout(self.bucket.fields(self.config))

    def views(self, buf):
        return views(buf, self.layout()[0])

    def empty(self, pad: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        buf = np.zeros(self.layout()[1], np.uint8)
        v = self.views(buf)
        v["tokens"][:] = pad
        v["s_adduct"][:] = -1
        v["s_ce"][:] = np.nan
        v["p_slot"][:] = ABSENT
        if "c_tok" in v:
            v["c_tok"][:] = pad
            v["c_idx"][:] = np.arange(len(v["c_idx"]), dtype=np.int64)
        return buf, v


class Scorer(nn.Module):
    def __init__(self, model: Writer, prior: bool = True):
        super().__init__()
        self.model, self.prior = model, prior

    def forward(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor,
                evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.model
        owner, tokens = owner.long(), tokens.long()
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        ev = {k: evidence[k] for k in evidence_fields(m.config)}
        ctx_mem = ctx_mask = None
        if m.config.context > 0 and "c_tok" in evidence:
            c_tok = evidence["c_tok"]
            p_analog = evidence["p_analog"]
            c_present = (c_tok != m.config.pad).any(-1)
            memory, mask = m.encode(formula, **ev, p_analog=p_analog, c_present=c_present)
            peaks_start = 1 + m.config.spectra
            ctx_mem, ctx_mask = m.encode_context(formula, memory[:, peaks_start:], c_tok,
                                                 evidence["c_formula"], evidence["c_feat"], p_analog, p_w=evidence["p_w"])
        else:
            memory, mask = m.encode(formula, **ev)
        with_spectra = m.read(tokens, owner, formula, memory, mask, ctx_mem, ctx_mask)
        if self.prior:
            alone, alone_mask = m.encode_formula(formula)
            remaining = m.heavy(formula)[owner][:, None] - m.token_atoms[inputs].cumsum(1)
            formula_only = teacher_sums(m.decode(inputs, remaining, alone[owner], alone_mask[owner]), targets, m.config.pad)[:, 0]
        else:
            formula_only = torch.full_like(with_spectra[:, 0], torch.nan)
        return torch.stack([with_spectra[:, 0], formula_only, with_spectra[:, 1]], 1)


class ScoreStep(GraphedStep):
    def __init__(self, forward, shape: ScoreShape, device: torch.device, pool=lambda: None, *, fp32: bool = False):
        super().__init__(StaticBatch(shape, device), warmup=1, pool=pool)
        self.forward, self.dtype = forward, inference_autocast_dtype(device, fp32=fp32)
        self.evidence = (*evidence_fields(shape.config), *context_fields(shape.config))
        self.out = torch.zeros(shape.bucket.rows, 3, device=device)

    def _body(self) -> None:
        v = self.batch.views
        if self.dtype is None:
            require_fp32_matmul(self.out.device)
        with torch.no_grad(), cuda_autocast(self.out.device, self.dtype, cache_enabled=False):
            self.out.copy_(self.forward(v["tokens"], v["owner"], v["formula"], {k: v[k] for k in self.evidence}))


@njit(cache=True, nogil=True)
def fill_tokens(tokens, owner, start, slot, sp_tok, sp_off, spellings):
    for j in range(len(spellings)):
        a, b = sp_off[spellings[j]], sp_off[spellings[j] + 1]
        tokens[start + j, :b - a] = sp_tok[a:b]
        owner[start + j] = slot


class Candidates:
    def __init__(self, path: Path):
        t = pl.read_parquet(path / "cands.parquet")
        self.ik14, self.canonical = t["ik14"], t["canonical"].to_numpy()
        self.tok = np.load(path / "sp_tok.npy", mmap_mode="r")
        self.off, self.sp = np.load(path / "sp_off.npy"), np.load(path / "c_sp.npy")
        self.vocab = tuple(json.loads((path / "vocab.json").read_text())["tokens"])
        self.formula = np.load(path / "c_formula.npy") if (path / "c_formula.npy").exists() else None
        if (path / "build.json").exists():
            built = json.loads((path / "build.json").read_text())
            assert (len(self.ik14), int(self.sp[-1]), int(self.off[-1])) == (built["candidates"], built["spellings"], len(self.tok)) \
                and len(self.off) == built["spellings"] + 1, f"{path}: files of two builds (a `respell` cut short?)"

    def rows(self, ik14: pl.Series) -> np.ndarray:
        c = pl.DataFrame({"ik14": ik14}).join(pl.DataFrame({"ik14": self.ik14, "c": np.arange(len(self.ik14))}),
                                              on="ik14", how="left", maintain_order="left")["c"]
        assert c.null_count() == 0, "a list row outside the candidates' store: rerun `cands`"
        return c.to_numpy()


def s1_table() -> pl.DataFrame:
    rows = pl.read_parquet(KSEL / "lists.parquet").filter(pl.col("kind").is_in(["truth", "slice"]))
    rows = rows.group_by("qid", "ik14", maintain_order=True).agg(is_true=pl.col("is_true").any())
    db = pl.scan_parquet(PACK.parents[1] / "db/structures.parquet").select("ik14", "smiles").join(
        rows.select("ik14").unique().lazy(), on="ik14", how="semi").collect()
    truth = pl.read_parquet(KSEL / "queries.parquet", columns=["qid", "mol_id"]).join(
        pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"]).select(pl.col("mol_id").cast(pl.Int64), truth="smiles"), on="mol_id")
    t = rows.join(db, on="ik14", how="left", maintain_order="left").join(truth.select("qid", "truth"), on="qid", how="left",
                                                                         maintain_order="left")
    t = t.with_columns(smiles=pl.when(pl.col("smiles").is_null() & pl.col("is_true")).then("truth").otherwise("smiles")).drop("truth")
    assert t["smiles"].null_count() == 0, "a development list row without a structure"
    return t


def bucket_queries(queries: pl.DataFrame) -> pl.DataFrame:
    kept = []
    for (pool, cls), n in BUCKET_DRAW.items():
        cell = queries.filter((pl.col("pool") == pool) & (pl.col("cls") == cls))
        kept.append(cell if n is None or n >= len(cell) else cell.sample(n, seed=BUCKET_SEED))
    return pl.concat(kept).sort("qid")


def bucket_table(queries: pl.DataFrame, store, shortlist: pl.DataFrame, workers: int = 1) -> pl.DataFrame:
    from casmi.models.e2s.isomers import COCONUT, LOTUS, _vector

    own = store.rows_of(queries["smiles"].to_list(), workers)
    parts = []
    for q, truth in zip(queries.iter_rows(named=True), own.tolist(), strict=True):
        vector = _vector(q["formula"])
        g = int(store.groups_of(vector)[0]) if vector is not None else -1
        rows = np.arange(store.group_off[g], store.group_off[g] + store.group_rep[g], dtype=np.int64) if g >= 0 else np.zeros(0, np.int64)
        assert truth < 0 or truth in rows, "the truth's database row is outside its formula's bucket"
        part = pl.DataFrame({"ik14": np.asarray(store.ik14[rows]).astype(str), "is_true": rows == truth,
                             "smiles": store.smiles(rows), "row": rows,
                             "member": (np.asarray(store.flags[rows]) & (COCONUT | LOTUS)) != 0},
                            schema_overrides={"ik14": pl.String, "smiles": pl.String})
        if truth < 0:
            assert q["key"][:14] not in part["ik14"], "a database row carries the key of a truth the database lacks"
            part = pl.concat([part, pl.DataFrame({"ik14": [q["key"][:14]], "is_true": [True], "smiles": [q["smiles"]],
                                                  "row": [-1], "member": [False]}, schema=part.schema)])
        parts.append(part.select(pl.lit(q["qid"], pl.UInt32).alias("qid"), pl.all(), bucket=pl.col("row") >= 0))
    held = pl.concat(parts)
    listed = shortlist.select(pl.col("qid").cast(pl.UInt32), "ik14", "is_true", "smiles").join(
        queries.select(pl.col("qid").cast(pl.UInt32)), on="qid", how="semi").unique(["qid", "ik14"], keep="first", maintain_order=True)
    beside = listed.join(held, on=["qid", "ik14"], how="anti").with_columns(
        row=pl.lit(-1, pl.Int64), member=pl.lit(False), bucket=pl.lit(False))
    on_list = listed.select("qid", "ik14", w1=pl.lit(True))
    return pl.concat([held, beside.select(held.columns)]).join(on_list, on=["qid", "ik14"], how="left", maintain_order="left").with_columns(
        pl.col("w1").fill_null(False)).sort("qid", maintain_order=True)


def _digest(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replace(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)


def _spelling_inputs(t: pl.DataFrame, tokens: tuple[str, ...], random: int, spelled: bool, drawing: bool,
                     max_tautomers: int | None, chunk: int) -> str:
    h = hashlib.sha256(json.dumps([SPELLING_RULES, list(tokens), random, spelled, drawing, max_tautomers, chunk]).encode())
    for col in ("ik14", "smiles"):
        h.update("\n".join(t[col].cast(pl.String).fill_null("").to_list()).encode())
        h.update(b"\0")
    return h.hexdigest()


def write_candidates(out: Path, rows: pl.DataFrame, tokens: tuple[str, ...], random: int, workers: int,
                     formulas: bool = False, spelled: bool = False, drawing: bool = False,
                     max_tautomers: int | None = None, chunk: int = SPELL_CHUNK) -> dict:
    assert not (spelled and random), "structures given as spellings have no molecule to respell"
    assert not (spelled and drawing), "structures given as spellings are not redrawn"
    out.mkdir(parents=True, exist_ok=True)
    t = rows.unique("ik14", keep="first", maintain_order=True)
    parts, n = out / "parts", -(-len(t) // chunk)
    digest = _spelling_inputs(t, tokens, random, spelled, drawing, max_tautomers, chunk)
    meta = parts / "inputs.json"
    if parts.exists() and (not meta.exists() or json.loads(meta.read_text())["digest"] != digest):
        print(f"{parts}: parts of other structures or rules; spelling from the start", file=sys.stderr, flush=True)
        shutil.rmtree(parts)
    parts.mkdir(exist_ok=True)
    _replace(meta, (json.dumps({"digest": digest, "structures": len(t), "chunk": chunk}) + "\n").encode())
    part = [parts / f"{k:05d}.npz" for k in range(n)]
    todo = [k for k in range(n) if not part[k].exists()]
    pool_usage = usage.Workers()
    if todo:
        smiles = t["smiles"].to_list()
        bounds = [(k, k * chunk, min((k + 1) * chunk, len(t))) for k in todo]
        if drawing:
            from casmi.core.chem import CanonicalDrawings

            ids = [i for _, a, b in bounds for i in range(a, b)]
            drawn = dict(zip(ids, CanonicalDrawings(max_tautomers).drawings([smiles[i] for i in ids], workers), strict=True))
            tasks = ((i, smiles[i], random, drawn[i]) for _, a, b in bounds for i in range(a, b))
        else:
            tasks = ((i, smiles[i], random) for _, a, b in bounds for i in range(a, b))
        start, done = time.monotonic(), 0
        with mp.get_context("forkserver").Pool(workers, _init_spell, (tokens, drawing, max_tautomers)) as pool:
            results = pool.imap(_encode if spelled else _spell, tasks, chunksize=64)
            for j, (k, a, b) in enumerate(bounds):
                got = [next(results) for _ in range(a, b)]
                for _, _, _, used in got:
                    pool_usage.add(used)
                flat = [ids for _, spellings, _, _ in got for ids in spellings]
                tmp = parts / f"{k:05d}.tmp.npz"
                np.savez(tmp, tok=np.concatenate(flat) if flat else np.zeros(0, np.uint8),
                         length=np.array([len(x) for x in flat], np.int64),
                         counts=np.array([len(s) for _, s, _, _ in got], np.int64),
                         canonical=np.array([c for _, _, c, _ in got], bool))
                with open(tmp, "rb+") as f:
                    os.fsync(f.fileno())
                tmp.rename(part[k])
                done += b - a
                if n > 1:
                    s = time.monotonic() - start
                    left = sum(b2 - a2 for _, a2, b2 in bounds[j + 1:])
                    print(f"spelled part {k + 1}/{n} ({len(todo) - j - 1} to go): {done:,} structures in {s:.0f}s, "
                          f"{done / s:.0f}/s, about {left * s / done:.0f}s left", file=sys.stderr, flush=True)
    read = [np.load(p) for p in part]
    tok = np.concatenate([z["tok"] for z in read]) if read else np.zeros(0, np.uint8)
    length = np.concatenate([z["length"] for z in read]) if read else np.zeros(0, np.int64)
    counts = np.concatenate([z["counts"] for z in read]) if read else np.zeros(0, np.int64)
    canonical = np.concatenate([z["canonical"] for z in read]) if read else np.zeros(0, bool)
    np.save(out / "sp_tok.npy", tok)
    np.save(out / "sp_off.npy", np.concatenate([[0], np.cumsum(length)]).astype(np.int64))
    np.save(out / "c_sp.npy", np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
    (out / "vocab.json").write_text(json.dumps({"tokens": tokens}) + "\n")
    if formulas:
        from casmi.models.inverse.annotate import formula_counts

        np.save(out / "c_formula.npy", formula_counts(t["formula"].to_list()))
    t.select("ik14", spellings=pl.Series(counts.astype(np.int32)), canonical=pl.Series(canonical, dtype=pl.Boolean)).write_parquet(
        out / "cands.parquet")
    shutil.rmtree(parts)
    return {"rows": len(rows), "candidates": len(t), "spelled": int((counts > 0).sum()), "spellings": int(counts.sum()),
            "canonical": int(canonical.sum()), "random": random, "drawing": drawing, "max_tautomers": max_tautomers,
            "workers": workers, "parts": n, "parts_resumed": n - len(todo), "pool": pool_usage.report()}


def respell(out: Path, smiles: dict[str, str]) -> dict:
    built = json.loads((out / "build.json").read_text())
    c = pl.read_parquet(out / "cands.parquet")
    tok, off, sp = np.load(out / "sp_tok.npy"), np.load(out / "sp_off.npy"), np.load(out / "c_sp.npy")
    todo = np.flatnonzero(c["spellings"].to_numpy() == 0)
    _init_spell(tuple(json.loads((out / "vocab.json").read_text())["tokens"]), built["drawing"], built.get("max_tautomers"))
    got = [_spell((int(i), smiles[c["ik14"][int(i)]], built["random"]))[1:3] for i in todo]
    at = np.repeat(todo, [len(ids) for ids, _ in got])
    flat = [x for ids, _ in got for x in ids]
    if flat:
        tok = np.insert(tok, np.repeat(off[sp[at]], [len(x) for x in flat]), np.concatenate(flat))
        off = np.concatenate([[0], np.cumsum(np.insert(np.diff(off), sp[at], [len(x) for x in flat]))]).astype(np.int64)
        counts = c["spellings"].to_numpy().astype(np.int64)
        np.add.at(counts, at, 1)
        sp = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    canonical = c["canonical"].to_numpy().copy()
    canonical[todo] = [ok for _, ok in got]
    report = {"unspelled": len(todo), "respelled": int(sum(bool(ids) for ids, _ in got)), "spellings_added": len(flat),
              "still_unspelled": [c["ik14"][int(i)] for i, (ids, _) in zip(todo, got, strict=True) if not ids]}
    if not flat:
        return report
    built["spelled"] += report["respelled"]
    built["spellings"] += len(flat)
    built["canonical"] = int(canonical.sum())
    built["respells"] = [*built.get("respells", []), {k: v for k, v in report.items() if k != "still_unspelled"}]
    for name, x in (("sp_tok", tok), ("sp_off", off), ("c_sp", sp)):
        np.save(out / f"{name}.new.npy", x)
    c.with_columns(spellings=pl.Series(np.diff(sp).astype(np.int32)), canonical=pl.Series(canonical)).write_parquet(
        out / "cands.new.parquet")
    (out / "build.new.json").write_text(json.dumps(built, indent=1) + "\n")
    for name in ("sp_tok.npy", "sp_off.npy", "c_sp.npy", "cands.parquet", "build.json"):
        (out / name.replace(".", ".new.", 1)).rename(out / name)
    return report


def holdout_table(holdout: Path, pack: WriterPack, store, workers: int) -> pl.DataFrame:
    from casmi.models.aligned.holdout import queries

    q = queries(pack, holdout).select("qid", "mol_id").join(
        pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "smiles", "formula"]).select(pl.col("mol_id").cast(pl.Int64), "key", "smiles", "formula"),
        on="mol_id", how="left", maintain_order="left")
    none = pl.DataFrame(schema={"qid": pl.UInt32, "ik14": pl.String, "is_true": pl.Boolean, "smiles": pl.String})
    t = bucket_table(q, store, none, workers)
    assert t.filter("is_true").group_by("qid").len()["len"].max() == 1 and t.filter("is_true")["row"].max() < 0, \
        "a hold-out truth the store holds"
    return t


def cands(lists: str, workers: int, holdout: Path | None = None, pack: Path = PACK, store: Path | None = None,
          proposals: Path | None = None, max_tautomers: int | None = None) -> None:
    from casmi.models.aligned.pack import vocab

    start = time.monotonic()
    out = store if lists == "proposals" else CANDS[lists]
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        if lists == "w1":
            from casmi.models.omni.evaluate import table

            rows = table()
        elif lists == "w1_all":
            from casmi.models.e2s.evaluate import W1_SHORT

            rows = pl.read_parquet(W1_SHORT)
        elif lists == "bucket":
            from casmi.models.e2s.evaluate import SPLIT_QUERIES
            from casmi.models.e2s.isomers import IsomerStore
            from casmi.models.omni.evaluate import table
            from casmi.core.queries import read_queries

            rows = bucket_table(bucket_queries(read_queries(SPLIT_QUERIES)), IsomerStore.open(unmasked=True), table(), workers)
            rows.drop("smiles").write_parquet(out / "table.parquet")
        elif lists == "holdout":
            from casmi.models.e2s.isomers import IsomerStore

            rows = holdout_table(holdout, WriterPack(pack), IsomerStore.open(unmasked=True), workers)
            rows.drop("smiles").write_parquet(out / "table.parquet")
        elif lists == "proposals":
            from casmi.models.aligned.holdout import queries

            rows = pl.read_parquet(proposals, columns=["qid", "ik14", "smiles", "is_true"]).sort("qid", maintain_order=True)
            read = set(queries(WriterPack(pack), holdout)["qid"].to_list())
            assert set(rows["qid"].unique().to_list()) <= read, "a proposal for a query the hold-out does not read"
            assert rows.group_by("qid", "ik14").len()["len"].max() == 1, "a structure proposed twice for a query"
            rows.drop("smiles").with_columns(row=pl.lit(-1, pl.Int64)).write_parquet(out / "table.parquet")
        else:
            rows = s1_table()
            rows.select("qid", "ik14", "is_true").write_parquet(out / "table.parquet")
        written = write_candidates(out, rows, vocab().tokens, RANDOM[lists], workers, formulas=lists == "w1_all",
                                   drawing=lists in HOLDOUT_READ, max_tautomers=max_tautomers)
        report = {"lists": lists, "lists_sha256": _digest(KSEL / "lists.parquet") if lists == "s1" else _digest(holdout) if lists in HOLDOUT_READ else None,
                  "proposals": str(proposals) if proposals else None, "proposals_sha256": _digest(proposals) if proposals else None,
                  "queries": rows["qid"].n_unique(), **written, "seconds": time.monotonic() - start, "main": usage.process()}
    report["scope"] = scope.report()
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def respell_lists(lists: str) -> None:
    from casmi.models.e2s.isomers import IsomerStore

    assert lists in ("bucket", "holdout"), "a whole-bucket list's table holds each rival's database row"
    start, out = time.monotonic(), CANDS[lists]
    c = pl.read_parquet(out / "cands.parquet", columns=["ik14", "spellings"]).filter(pl.col("spellings") == 0)
    t = pl.read_parquet(out / "table.parquet", columns=["ik14", "row"]).join(c, on="ik14", how="semi").unique("ik14", keep="first")
    assert t.height == c.height and (t["row"] >= 0).all(), "an unspelled candidate the database does not hold"
    report = respell(out, dict(zip(t["ik14"], IsomerStore.open(unmasked=True).smiles(t["row"].to_numpy()), strict=True)))
    report |= {"lists": lists, "seconds": time.monotonic() - start, "main": usage.process()}
    print(json.dumps(report, indent=1))


def aggregate(table_row: np.ndarray, first: np.ndarray, nll: np.ndarray, rows: int) -> dict[str, np.ndarray]:
    out = {k: np.full(rows, np.nan) for k in SCORES}
    total = np.full(rows, -np.inf)
    np.logaddexp.at(total, table_row, -nll[:, 0])
    out["writer"] = np.where(np.isfinite(total), total, np.nan)
    out["writer_canon"][table_row[first]] = -nll[first, 0]
    out["writer_prior"][table_row[first]] = -nll[first, 1]
    out["writer_pmi"] = out["writer_canon"] - out["writer_prior"]
    return out


@dataclass
class Plan:
    rows: int
    table_row: np.ndarray
    first: np.ndarray
    batches: Iterable[tuple[int, torch.Tensor, np.ndarray]]
    spelling: np.ndarray


def plan(pack: WriterPack | Acquired, config: WriterConfig, store: Candidates, cand: np.ndarray, bounds: np.ndarray,
         spectra: list[np.ndarray | None], formula: np.ndarray, random: bool, *,
         analogs: tuple[AnalogStore, list[tuple[np.ndarray, np.ndarray]], WriterPack] | None = None) -> Plan:
    assert store.vocab == pack.vocab.tokens, "the candidates and the pack disagree on the vocabulary"
    counts = store.sp[cand + 1] - store.sp[cand] if random else store.canonical[cand].astype(np.int64)
    ends = np.cumsum(counts)
    start = np.repeat(store.sp[cand], counts)
    spellings = start + np.arange(ends[-1]) - np.repeat(ends - counts, counts)
    first = (spellings == start) & np.repeat(store.canonical[cand], counts)
    edges = np.concatenate([[0], ends])[bounds]
    hypothesis = np.unique(formula, axis=0, return_inverse=True)
    return Plan(len(cand), np.repeat(np.arange(len(cand)), counts), first,
                _pack(pack, config, store, spellings, edges, spectra, hypothesis[0], np.repeat(hypothesis[1].ravel(), counts), analogs),
                spellings)


def _pack(pack: WriterPack | Acquired, config: WriterConfig, store: Candidates, spellings: np.ndarray, edges: np.ndarray,
          spectra: list, formulas: np.ndarray, hypothesis: np.ndarray,
          analogs: tuple[AnalogStore, list[tuple[np.ndarray, np.ndarray]], WriterPack] | None = None) -> Iterator:
    shapes, pad = [ScoreShape(b, config) for b in BUCKETS], pack.vocab.pad
    acquired = (pack.peak_off, pack.p_mz, pack.p_w, pack.s_adduct, pack.s_ce, pack.s_pmz)
    deltas = np.asarray(pack.adduct_deltas)
    el_mass = np.asarray(ELEMENT_MASSES, np.float64)
    if analogs is not None:
        an_store, an_list, ref_pack = analogs
        ref_m_sp = np.asarray(ref_pack.m_sp)
        ref_sp_off = np.asarray(ref_pack.sp_off)
        ref_sp_tok = ref_pack.sp_tok
        ref_m_f = np.asarray(ref_pack.m_formula)
    bucket = bucket_of(np.diff(store.off)[spellings], BUCKETS)
    open_ = [s.empty(pad) for s in shapes]
    slots: list[dict[tuple[int, int], int]] = [{} for _ in shapes]
    held: list[list[np.ndarray]] = [[] for _ in shapes]
    filled = [0] * len(shapes)

    def close(b: int) -> tuple[int, torch.Tensor, np.ndarray]:
        out = b, torch.from_numpy(open_[b][0]), np.concatenate(held[b])
        open_[b], slots[b], held[b], filled[b] = shapes[b].empty(pad), {}, [], 0
        return out

    for g, rows in enumerate(spectra):
        if rows is None or len(rows) == 0:
            continue
        rows = np.asarray(rows, np.int64)[: config.spectra]
        at = np.arange(edges[g], edges[g + 1])
        if not len(at):
            continue
        order = np.lexsort((hypothesis[at], bucket[at]))
        at = at[order]
        cuts = np.flatnonzero(np.r_[True, (bucket[at][1:] != bucket[at][:-1]) | (hypothesis[at][1:] != hypothesis[at][:-1]), True])
        for a, z in zip(cuts[:-1], cuts[1:], strict=True):
            where, b, f = at[a:z], int(bucket[at[a]]), int(hypothesis[at[a]])
            if b == len(BUCKETS):
                continue
            while len(where):
                if (g, f) not in slots[b]:
                    if len(slots[b]) == SLOTS:
                        yield close(b)
                    slot = slots[b][g, f] = len(slots[b])
                    v = open_[b][1]
                    v["formula"][slot] = formulas[f]
                    if config.lossless:
                        caps, floors, _ = no_aug(len(rows))
                        copy_peaks_lossless(slot, rows, caps, floors, *acquired, *_acquired_lossless(v))
                    else:
                        copy_peaks(slot, rows, config.peaks // len(rows), *acquired, *_acquired(v))
                    annotate(v, slot, formulas[f], deltas, isotopes=config.lossless)
                    if config.context > 0 and analogs is not None:
                        nb_m, nb_s = an_list[g]
                        q_mass = float(formulas[f].astype(np.float64) @ el_mass)
                        fill_analog_slots(v, slot, slot, q_mass, nb_m, nb_s,
                                          ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store)
                v = open_[b][1]
                take = min(len(where), BUCKETS[b].rows - filled[b])
                fill_tokens(v["tokens"], v["owner"], filled[b], slots[b][g, f], store.tok, store.off, spellings[where[:take]])
                held[b].append(where[:take])
                filled[b] += take
                where = where[take:]
                if filled[b] == BUCKETS[b].rows:
                    yield close(b)
    for b in range(len(BUCKETS)):
        if filled[b]:
            yield close(b)


class ListReader:
    def __init__(self, model: Writer, device: torch.device, pool=lambda: None, prior: bool = True, *,
                 fp32: bool = False, overlap: bool = False):
        forward = compile_static(Scorer(model, prior), variants=len(BUCKETS))
        self.steps = [ScoreStep(forward, ScoreShape(b, model.config), device, pool, fp32=fp32) for b in BUCKETS]
        self.overlap = overlap
        self.gpu_s, self.batches = 0.0, 0

    def read(self, plan: Plan, log=None) -> dict[str, np.ndarray]:
        nll = np.full((len(plan.table_row), 2), np.nan)
        context = ThreadPoolExecutor(max_workers=1) if self.overlap else nullcontext()
        with context as executor:
            batches = _prefetch_batches(plan.batches, executor) if executor is not None else plan.batches
            for i, (b, buf, records) in enumerate(batches):
                tic = time.perf_counter()
                self.steps[b](buf)
                nll[records] = self.steps[b].out[: len(records), :2].double().cpu().numpy()
                self.gpu_s += time.perf_counter() - tic
                self.batches += 1
                if log is not None and i % 500 == 0:
                    log(f"{i} batches, {int(np.isfinite(nll[:, 0]).sum())}/{len(nll)} spellings")
        scored = np.isfinite(nll[:, 0])
        return aggregate(plan.table_row[scored], plan.first[scored], nll[scored], plan.rows)


class TokenScorer(nn.Module):
    def __init__(self, model: Writer):
        super().__init__()
        self.model = model

    def forward(self, tokens: torch.Tensor, owner: torch.Tensor, formula: torch.Tensor,
                evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.model
        owner, tokens = owner.long(), tokens.long()
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        remaining = m.heavy(formula)[owner][:, None] - m.token_atoms[inputs].cumsum(1)
        memory, mask = m.encode(formula, **evidence)
        cond = token_nll(m.decode(inputs, remaining, memory[owner], mask[owner]), targets, m.config.pad)
        alone, alone_mask = m.encode_formula(formula)
        prior = token_nll(m.decode(inputs, remaining, alone[owner], alone_mask[owner]), targets, m.config.pad)
        return torch.stack([cond, prior], -1)


class TokenStep(GraphedStep):
    def __init__(self, forward, shape: ScoreShape, device: torch.device, pool=lambda: None, *,
                 output_dtype=torch.float32, fp32: bool = False):
        super().__init__(StaticBatch(shape, device), warmup=1, pool=pool)
        self.forward, self.dtype = forward, inference_autocast_dtype(device, fp32=fp32)
        self.evidence = evidence_fields(shape.config)
        self.out = torch.zeros(shape.bucket.rows, shape.bucket.length - 1, 2, device=device, dtype=output_dtype)

    def _body(self) -> None:
        v = self.batch.views
        if self.dtype is None:
            require_fp32_matmul(self.out.device)
        with torch.no_grad(), cuda_autocast(self.out.device, self.dtype, cache_enabled=False):
            self.out.copy_(self.forward(v["tokens"], v["owner"], v["formula"], {k: v[k] for k in self.evidence}))


def _prefetch_batches(batches, executor):
    batches = iter(batches)

    def prepare():
        batch = next(batches, None)
        if batch is not None:
            bucket, wire, records = batch
            return bucket, wire.pin_memory(), records
        return None

    future = executor.submit(prepare)
    while (batch := future.result()) is not None:
        future = executor.submit(prepare)
        yield batch


def _scatter_tokens(out, off, lengths, records, got):
    positions = np.arange(got.shape[1])
    held = positions < lengths[records][:, None]
    out[(off[records][:, None] + positions)[held]] = got[held]


class TokenReader:
    def __init__(self, model: Writer, device: torch.device, pool=lambda: None, *, overlap: bool = True,
                 fp32: bool = False):
        forward = compile_static(TokenScorer(model), variants=len(BUCKETS))
        self.output_dtype = torch.float32 if fp32 else torch.float16
        dtype = self.output_dtype if overlap else torch.float32
        self.steps = [TokenStep(forward, ScoreShape(b, model.config), device, pool, output_dtype=dtype, fp32=fp32)
                      for b in BUCKETS]
        self.overlap = overlap
        self.gpu_s, self.batches = 0.0, 0

    def read(self, plan: Plan, store: Candidates, log=None, *, profile=None) -> tuple[np.ndarray, np.ndarray]:
        lengths = np.diff(store.off)[plan.spelling] - 1
        off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        numpy_dtype = np.float32 if self.output_dtype == torch.float32 else np.float16
        out = np.full((off[-1], 2), np.nan, numpy_dtype)
        buckets = [dict(batches=0, target_slots=0, input_wait_s=0., warm_s=0., capture_s=0., steady_s=0.,
                        output_wait_s=0., scatter_s=0.) for _ in BUCKETS] if profile is not None else None
        stamps = []
        pending = None
        if self.overlap:
            size = max(step.out.numel() for step in self.steps)
            buffers = [(torch.empty(size, dtype=self.output_dtype, pin_memory=True), torch.cuda.Event())
                       for _ in range(2)]

        def retire(bucket, records, values, event=None):
            before = time.perf_counter()
            if event is not None:
                event.synchronize()
            copied = time.perf_counter()
            _scatter_tokens(out, off, lengths, records, values.numpy())
            after = time.perf_counter()
            if buckets is not None:
                buckets[bucket]["output_wait_s"] += copied - before
                buckets[bucket]["scatter_s"] += after - copied
            return after

        context = ThreadPoolExecutor(max_workers=1) if self.overlap else nullcontext()
        with context as executor:
            batches = _prefetch_batches(plan.batches, executor) if executor is not None else plan.batches
            after = time.perf_counter()
            for i, (b, buf, records) in enumerate(batches):
                tic = time.perf_counter()
                step = self.steps[b]
                sample = False
                if buckets is not None:
                    stats = buckets[b]
                    stats["input_wait_s"] += tic - after
                    stats["batches"] += 1
                    stats["target_slots"] += step.out.numel() // 2
                    phase = "steady_s" if step.graph is not None else "warm_s" if step.calls == 0 else "capture_s"
                    sample = phase == "steady_s" and stats["batches"] % 16 == 0
                    if sample:
                        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        begin.record()
                        stamps.append((b, begin, end))
                step(buf)
                if sample:
                    end.record()
                if buckets is not None and phase != "steady_s":
                    torch.cuda.current_stream().synchronize()
                ready = time.perf_counter()
                result = step.out[: len(records)]
                if self.overlap:
                    host, event = buffers[i % len(buffers)]
                    view = host[: result.numel()].view(result.shape)
                    view.copy_(result, non_blocking=True)
                    event.record()
                    if pending is not None:
                        retire(*pending)
                    pending = b, records, view, event
                else:
                    host = result.to(self.output_dtype).cpu()
                    if buckets is not None:
                        buckets[b]["output_wait_s"] += time.perf_counter() - ready
                    retire(b, records, host)
                after = time.perf_counter()
                self.gpu_s += after - tic
                if buckets is not None:
                    stats[phase] += (after if phase == "steady_s" else ready) - tic
                self.batches += 1
                if log is not None and i % 500 == 0:
                    log(f"{i} batches")
        if pending is not None:
            tic = time.perf_counter()
            self.gpu_s += retire(*pending) - tic
        if profile is not None:
            for b, stats in enumerate(buckets):
                gpu_ms = [a.elapsed_time(z) for k, a, z in stamps if k == b]
                stats["sampled_replay_ms"] = float(np.median(gpu_ms)) if gpu_ms else None
                stats["sampled_batches"] = len(gpu_ms)
            profile["estimated_device_s"] = sum(
                (stats["sampled_replay_ms"] or 0) * stats["batches"] / 1000 for stats in buckets
            )
            profile["buckets"] = buckets
        return out, off


POOL = 16
TURNS = 5


@dataclass(frozen=True)
class GameBucket:
    length: int
    queries: int

    def fields(self, c: WriterConfig) -> dict:
        return Bucket(self.length, self.queries, 0).fields(c) | {
            "tokens": (np.uint8, (self.queries, POOL, self.length)), "slot": (np.uint8, (self.queries, c.board)),
            "ruled": (np.uint8, (self.queries, c.board))}


GAME_BUCKETS = (GameBucket(56, 64), GameBucket(88, 40), GameBucket(MAX_LEN, 20))


class Turn(nn.Module):
    def __init__(self, model: Writer):
        super().__init__()
        self.model = model

    def forward(self, tokens: torch.Tensor, formula: torch.Tensor, evidence: dict[str, torch.Tensor], slot: torch.Tensor,
                ruled: torch.Tensor) -> torch.Tensor:
        m = self.model
        queries, pool, length = tokens.shape
        tokens = tokens.long()
        board = tokens.gather(1, slot.long()[..., None].expand(-1, -1, length))
        memory, mask = m.encode(formula, **evidence, board=board, ruled=ruled)
        own = torch.arange(queries, device=tokens.device).repeat_interleave(pool)
        return -m.read(tokens.flatten(0, 1), own, formula, memory, mask)[:, 0].view(queries, pool)


class TurnStep(GraphedStep):
    def __init__(self, forward, shape: ScoreShape, device: torch.device, pool=lambda: None):
        super().__init__(StaticBatch(shape, device), warmup=1, pool=pool)
        self.forward, self.dtype = forward, amp_dtype(device)
        self.evidence = evidence_fields(shape.config)
        self.out = torch.zeros(shape.bucket.queries, POOL, device=device)

    def _body(self) -> None:
        v = self.batch.views
        with torch.no_grad(), cuda_autocast(self.out.device, self.dtype, cache_enabled=False):
            self.out.copy_(self.forward(v["tokens"], v["formula"], {k: v[k] for k in self.evidence}, v["slot"], v["ruled"]))


def play(turn, real: np.ndarray, board: int, turns: int = TURNS) -> tuple[np.ndarray, np.ndarray]:
    q, p = real.shape
    assert turns <= board <= p, "every guess must fit the board"
    rows, slots = np.arange(q), np.arange(board)
    slot, ruled = np.tile(slots, (q, 1)), np.zeros((q, board), bool)
    made, place = ~real, np.full((q, p), p)
    for t in range(turns):
        score = np.where(made, -np.inf, turn(slot, ruled))
        if t == 0:
            first = score
        g = score.argmax(1)
        live = ~made[rows, g]
        place[rows[live], g[live]] = t
        made[rows[live], g[live]] = True
        swap = live & ~(slot == g[:, None]).any(1)
        slot[rows[swap], np.where(ruled, -1, slots).max(1)[swap]] = g[swap]
        ruled |= (slot == g[:, None]) & live[:, None]
    rest = np.argsort(np.where(made, np.inf, -score), axis=1, kind="stable")
    after = np.empty_like(rest)
    after[rows[:, None], rest] = np.arange(p)
    return np.where(place < p, place, turns + after), first


class BoardRead:
    def __init__(self, model: Writer, device: torch.device, pool=lambda: None):
        assert model.config.board >= TURNS, "the network has no board to play on"
        forward = compile_static(Turn(model), variants=len(GAME_BUCKETS))
        self.config = model.config
        self.shapes = [ScoreShape(b, model.config) for b in GAME_BUCKETS]
        self.steps = [TurnStep(forward, s, device, pool) for s in self.shapes]

    def batches(self, pack: WriterPack, store: Candidates, pools: list[np.ndarray], spectra: list[np.ndarray],
                formula: np.ndarray) -> Iterator[tuple[int, np.ndarray, dict, np.ndarray]]:
        acquired = (pack.peak_off, pack.p_mz, pack.p_w, pack.s_adduct, pack.s_ce, pack.s_pmz)
        deltas, lengths = np.asarray(pack.adduct_deltas), np.diff(store.off)
        longest = np.array([lengths[store.sp[c]].max() if len(c) else 0 for c in pools])
        bucket = bucket_of(longest, GAME_BUCKETS)
        for b, shape in enumerate(self.shapes):
            mine = np.flatnonzero((bucket == b) & (longest > 0))
            for a in range(0, len(mine), GAME_BUCKETS[b].queries):
                part = mine[a:a + GAME_BUCKETS[b].queries]
                buf, v = shape.empty(pack.vocab.pad)
                for i, g in enumerate(part):
                    rows = np.asarray(spectra[g], np.int64)[: self.config.spectra]
                    v["formula"][i] = formula[g]
                    if self.config.lossless:
                        caps, floors, _ = no_aug(len(rows))
                        copy_peaks_lossless(i, rows, caps, floors, *acquired, *_acquired_lossless(v))
                    else:
                        copy_peaks(i, rows, self.config.peaks // len(rows), *acquired, *_acquired(v))
                    annotate(v, i, formula[g], deltas, isotopes=self.config.lossless)
                    for j, s in enumerate(store.sp[pools[g]]):
                        v["tokens"][i, j, :lengths[s]] = store.tok[store.off[s]:store.off[s + 1]]
                yield b, buf, v, part

    def read(self, pack: WriterPack, store: Candidates, pools: list[np.ndarray], spectra: list[np.ndarray],
             formula: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        place, first = [np.arange(len(c)) for c in pools], [np.zeros(len(c)) for c in pools]
        for b, buf, v, part in self.batches(pack, store, pools, spectra, formula):
            step, host = self.steps[b], torch.from_numpy(buf)

            def turn(slot: np.ndarray, ruled: np.ndarray) -> np.ndarray:
                v["slot"][:], v["ruled"][:] = slot, ruled  # noqa: B023 (called within this iteration)
                step(host)  # noqa: B023
                return step.out.double().cpu().numpy()  # noqa: B023

            placed, score = play(turn, v["tokens"][:, :, 0] != pack.vocab.pad, self.config.board)
            for i, g in enumerate(part):
                place[g], first[g] = placed[i, :len(pools[g])], score[i, :len(pools[g])]
        return place, first

    def warm(self, pack: WriterPack, store: Candidates, pools: list[np.ndarray], spectra: list[np.ndarray],
             formula: np.ndarray) -> list[tuple[TurnStep, torch.Tensor]]:
        lengths = np.diff(store.off)
        short = [g for g, c in enumerate(pools) if len(c) and lengths[store.sp[c]].max() <= GAME_BUCKETS[0].length]
        assert short, "no query's pool fits the shortest bucket"
        _, buf, v, _ = next(self.batches(pack, store, [pools[g] for g in short], [spectra[g] for g in short], formula[short]))
        out = []
        for step, shape in zip(self.steps, self.shapes, strict=True):
            wide, w = shape.empty(pack.vocab.pad)
            n = min(len(v["formula"]), len(w["formula"]))
            for k in w:
                if k == "tokens":
                    w[k][:n, :, :v[k].shape[2]] = v[k][:n]
                elif k != "slot":
                    w[k][:n] = v[k][:n]
            w["slot"][:] = np.arange(self.config.board)
            out.append((step, torch.from_numpy(wide)))
        return out


S1_SCORES = {"own": "log p(canonical spelling | spectra, formula)",
             "pmi": "what the spectra add: log p(structure | spectra, formula) - log p(structure | formula)",
             "prior": "log p(structure | formula), no spectrum: the learned structure prior's ranking",
             "board": f"log p(structure | spectra, formula, a board of the query's best {{board}} candidates by `own`, all "
                      f"open), over its best {POOL} by `own`; the rest keep `own`'s order below (runs with a board only)",
             "seq": f"the list the network emits by playing the guessing game over its best {POOL} candidates by `own`: "
                    f"each of {TURNS} guesses its likeliest structure given the board, then ruled out; the rest in the last "
                    f"turn's order, then `own`'s (runs with a board only)"}
S1_KEYS = {"own": "writer_canon", "pmi": "writer_pmi", "prior": "writer_prior"}
S1_ROWS = ("Development lists (data/e2s/ksel, the queries omni's val/ reads), each truth against the database structures "
           "of its formula (kread's `slice` rivals: identical rows and metric to omni's tag of this name). {what} of "
           "{score}. sel = mean of the Enveda-180 queries' and the others' means. A rival the writer cannot spell (37 rows) "
           "is level with the truth (its rank in expectation under a random place; from 2026-11-18, above the truth "
           "before); a query without a read scores 0.")


def slice_ranks(score: np.ndarray, q: np.ndarray, is_true: np.ndarray, queries: int) -> dict[str, np.ndarray]:
    from casmi.models.e2s.kread import ranks, rr_top1

    truth = np.full(queries, np.nan)
    truth[q[is_true]] = score[is_true]
    score = np.where(np.isnan(score) & ~is_true, truth[q], score)
    better, tied, ok = ranks(score, q, is_true, ~is_true, queries)
    rr, top1 = rr_top1(better, tied)
    return {"rr": np.where(ok, rr, 0.0), "top1": np.where(ok, top1, 0.0)}


def split_ranks(ranks: dict[str, np.ndarray], e180: np.ndarray) -> dict:
    from casmi.models.e2s.kread import split

    return {k: split(x, e180) for k, x in ranks.items()}


def slice_read(score: np.ndarray, q: np.ndarray, is_true: np.ndarray, e180: np.ndarray) -> dict:
    return split_ranks(slice_ranks(score, q, is_true, len(e180)), e180)


def pools_of(score: np.ndarray, bounds: np.ndarray, size: int = POOL) -> list[np.ndarray]:
    out = []
    for a, z in zip(bounds[:-1], bounds[1:], strict=True):
        at = a + np.flatnonzero(np.isfinite(score[a:z]))
        out.append(at[np.argsort(-score[at], kind="stable")[:size]])
    return out


def listed(score: np.ndarray, pools: list[np.ndarray], place: list[np.ndarray]) -> np.ndarray:
    out = score.copy()
    for at, where in zip(pools, place, strict=True):
        if len(at):
            out[at] = score[at[0]] + 1.0 + len(at) - where
    return out


class S1Read:
    def __init__(self, reader: ListReader, pack: WriterPack, config: WriterConfig, game: BoardRead | None = None, *,
                 analogs: tuple[AnalogStore, dict[int, tuple[np.ndarray, np.ndarray]]] | None = None):
        self.reader, self.game, self.pack = reader, game, pack
        store = pack.path / "selection" if pack.guard else CANDS["s1"]
        self.store = Candidates(store)
        s1 = {int(q): (int(mol), np.asarray(rows, np.int64), pool == "e180") for q, mol, rows, pool in
              pack.queries.filter(set="s1").select("qid", "mol", "spectra", "pool").iter_rows()}
        table = store / "table.parquet"
        if pack.guard and pack.guard["selection"] != _digest(table):
            raise ValueError("writer fit view does not bind its selection lists")
        t = pl.read_parquet(table)
        if pack.holdout and not pack.guard:
            t = t.filter(pl.col("qid").is_in(list(s1)))
        qid = t["qid"].to_numpy()
        self.bounds = bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
        assert len(bounds) - 1 == t["qid"].n_unique(), "the table's rows are not grouped by query"
        if not pack.guard:
            built = json.loads((store / "build.json").read_text())["lists_sha256"]
            assert built == _digest(KSEL / "lists.parquet"), "the development lists changed: rerun `score cands --lists s1`"
        heads = [s1[int(q)] for q in qid[bounds[:-1]]]
        self.q, self.is_true = np.repeat(np.arange(len(heads)), np.diff(bounds)), t["is_true"].to_numpy()
        self.e180 = np.array([h[2] for h in heads])
        self.qid = qid[bounds[:-1]]
        self.cand, self.spectra = self.store.rows(t["ik14"]), [h[1] for h in heads]
        self.unscored = int(((np.diff(self.store.sp)[self.cand] == 0) & ~self.is_true).sum())
        self.formula = np.asarray(pack.m_formula)[[h[0] for h in heads]]
        plan_analogs = None
        if analogs is not None and config.context > 0:
            an_store, by_q = analogs
            empty_nb = (np.full(0, -1, np.int32), np.zeros((0, 2), np.float32))
            plan_analogs = (an_store, [by_q.get(int(q), empty_nb) for q in self.qid], pack)
        self.plan = plan(pack, config, self.store, self.cand, bounds, self.spectra, self.formula[self.q], random=False,
                         analogs=plan_analogs)
        self.plan.batches = list(self.plan.batches)

    def _pools(self, score: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        rows = [at if len(sp) else at[:0] for at, sp in zip(pools_of(score, self.bounds), self.spectra, strict=True)]
        return rows, [self.cand[at] for at in rows]

    def warm(self) -> list[tuple[GraphedStep, torch.Tensor]]:
        out = [(self.reader.steps[b], buf) for b, buf in {b: buf for b, buf, _ in reversed(self.plan.batches)}.items()]
        if self.game is not None:
            canonical = np.where(self.store.canonical[self.cand], 0.0, np.nan)
            out += self.game.warm(self.pack, self.store, self._pools(canonical)[1], self.spectra, self.formula)
        return out

    def per_query(self) -> dict[str, dict[str, np.ndarray]]:
        scores = self.reader.read(self.plan)
        scores = {name: scores[key] for name, key in S1_KEYS.items()}
        if self.game is not None:
            rows, pools = self._pools(scores["own"])
            place, first = self.game.read(self.pack, self.store, pools, self.spectra, self.formula)
            scores["seq"] = listed(scores["own"], rows, place)
            scores["board"] = listed(scores["own"], rows, [np.argsort(np.argsort(-x, kind="stable"), kind="stable") for x in first])
        return {name: slice_ranks(x, self.q, self.is_true, len(self.e180)) for name, x in scores.items()}

    def __call__(self) -> dict:
        return {name: split_ranks(read, self.e180) for name, read in self.per_query().items()}


def log_s1(writer, read: dict, step: int, board: int = 0) -> None:
    for name, by_what in read.items():
        score = S1_SCORES[name].format(board=board)
        for what, by in by_what.items():
            for part, x in by.items():
                writer.add_scalar(f"read/s1/slice/{name}/{what}/{part}", x, step,
                                  description=S1_ROWS.format(what={"rr": "RR@25", "top1": "P(rank 1)"}[what], score=score))
    own = read.get("seq", read["own"])
    for tag, x in (("sel_slice", own["rr"]["sel"]), ("rr_slice_e180", own["rr"]["e180"]),
                   ("rr_slice_other", own["rr"]["other"]), ("top1_slice", own["top1"]["all"])):
        writer.add_scalar(f"val/{tag}", x, step, description="The read/s1_slice_seq_* value of this name (a run without a board: "
                          "read/s1_slice_own_*). omni's val/sel also ranks other-formula and generated rows: compare with "
                          "omni on read/s1_slice_own_rr_sel.")


def dev(args: argparse.Namespace) -> None:
    from casmi.nn.tb import SummaryWriter

    model, state, device = _cuda(args.run)
    pack = WriterPack(args.pack)
    with torch.inference_mode():
        s1 = S1Read(ListReader(model, device), pack, model.config, BoardRead(model, device) if model.config.board else None)
        read = s1()
    writer = SummaryWriter(args.run / "tb")
    log_s1(writer, read, state["step"], model.config.board)
    writer.close()
    print(json.dumps({"run": str(args.run), "step": state["step"], "s1": {"slice": read, "unscored_rivals": s1.unscored}}, indent=1))


def _cuda(run: Path) -> tuple[Writer, dict, torch.device]:
    use_expandable_segments()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    return *load(run, device), device


def load(run: Path, device: torch.device) -> tuple[Writer, dict]:
    state = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model = Writer(config_of(state["config"]), Vocab(tuple(state["vocab"]))).to(device).eval()
    model.load_state_dict(state["model"])
    return model, state


def board(out: Path, report: dict, step: int, tb: Path) -> None:
    from casmi.nn.tb import SummaryWriter

    writer = SummaryWriter(tb)
    same = report["same_formula"]
    for name in SCORES:
        cells = same[name]["all"]["cells"]
        for score, label in (("score", name), ("fwd_readout", "fwd_readout")):
            for cell, v in cells[score].items():
                if v.get("rr25") is not None:
                    writer.add_scalar(f"w1/{label}_{cell.replace('/', '_').replace(' ', '_')}", v["rr25"], step,
                                      description="Same-formula RR@25 on W1's evaluation shortlist rows (casmi.models.omni.evaluate), "
                                                  "the code and rows omni-full2's W1 report uses.")
    for definition, by in report["headline"]["headline"].items():
        for name, v in by.items():
            writer.add_scalar(f"w1_headline/{definition}_{name}".replace(" ", "_"), v, step)
    writer.close()


def merge_shards(scores: Path, names: tuple[str, ...], shards: int) -> bool:
    records = [scores / f"writer.shard{k}of{shards}.json" for k in range(shards)]
    if not all(f.exists() for f in records):
        return False
    rec = [json.loads(f.read_text()) for f in records]
    same = ("run", "step", "lists", "trained_holdout", "holdout_sha256", "cands_sha256")
    assert all({k: r[k] for k in same} == {k: rec[0][k] for k in same} for r in rec), "shards of two reads"
    for name in names:
        parts = [scores / f"{name}.shard{k}of{shards}.parquet" for k in range(shards)]
        merged = pl.concat([pl.read_parquet(f) for f in parts]).sort("row")
        assert merged["row"].to_list() == list(range(merged.height)), "the shards do not cover the table"
        merged.drop("row").write_parquet(scores / f"{name}.parquet")
        for f in parts:
            f.unlink()
    total = {k: rec[0][k] for k in same} | {
        "rows": sum(r["rows"] for r in rec), "queries": sum(r["queries"] for r in rec), "shard": [0, 1], "shards": rec,
        "queries_unscored": sum(r["queries_unscored"] for r in rec), "batches": sum(r["batches"] for r in rec),
        "scored_rows": {k: sum(r["scored_rows"][k] for r in rec) for k in rec[0]["scored_rows"]},
        "gpu_s": sum(r["gpu_s"] for r in rec), "seconds": sum(r["seconds"] for r in rec)}
    (scores / "writer.json").write_text(json.dumps(total, indent=1) + "\n")
    for f in records:
        f.unlink()
    return True


def fill(scores: Path, rows: np.ndarray, new: dict[str, np.ndarray], record: dict, cands_sha: str) -> None:
    for name, x in new.items() if len(rows) else ():
        old = pl.read_parquet(scores / f"{name}.parquet")
        score = old["score"].to_numpy(allow_copy=True).astype(np.float64, copy=True)
        assert np.isnan(score[rows]).all(), "a fill over scored rows"
        score[rows] = x
        old.with_columns(score=pl.Series(score).fill_nan(None).cast(old["score"].dtype)).write_parquet(scores / f"{name}.new.parquet")
        (scores / f"{name}.new.parquet").rename(scores / f"{name}.parquet")
    total = json.loads((scores / "writer.json").read_text())
    record |= {"scored_rows": {k: int(np.isfinite(x).sum()) for k, x in new.items()}}
    for k, n in record["scored_rows"].items():
        total["scored_rows"][k] += n
    total["fills"] = [*total.get("fills", []), record]
    total["cands_sha256"] = cands_sha
    (scores / "writer.json").write_text(json.dumps(total, indent=1) + "\n")


def run(args: argparse.Namespace) -> None:
    from casmi.models.e2s.evaluate import SPLIT_QUERIES
    from casmi.models.omni.evaluate import report as w1_report
    from casmi.models.omni.evaluate import show
    from casmi.core.queries import read_queries

    start = time.monotonic()
    lists: str = args.lists
    assert lists in ("w1", "bucket", "holdout", "proposals"), \
        "run reads W1's truth-formula shortlist rows (w1), whole buckets (bucket, holdout) or a hold-out's proposals"
    assert (args.store is not None) == (lists == "proposals"), "--store names a proposals store, and only one"
    where = args.store if lists == "proposals" else CANDS.get(lists)
    table = TABLE if lists == "w1" else where / "table.parquet"
    out: Path = args.out or args.run / lists
    (out / "scores").mkdir(parents=True, exist_ok=True)
    if not (out / "table.parquet").exists():
        (out / "table.parquet").symlink_to(table.resolve())
    model, state, device = _cuda(args.run)
    pack, store = WriterPack(args.pack), Candidates(where)
    if model.config.lossless and "peaks_kept" in pack.build and not pack.build.get("isotopes", False):
        raise ValueError(f"lossless model requires an isotope-annotated 128-peak pack, got {args.pack}")
    cands_sha = _digest(where / "cands.parquet")
    assert pack.vocab.tokens == tuple(state["vocab"]), "the run and the pack disagree on the vocabulary"
    t = pl.read_parquet(table, columns=["qid", "ik14"]).with_row_index("row")
    shard, shards = args.shard
    assert 0 <= shard < shards and (shards == 1 or lists in ("bucket", *HOLDOUT_READ)), "a whole-bucket read is sharded"
    assert not (args.fill and shards > 1), "a fill reads the rows a finished read left unscored, at once"
    if args.fill:
        done = json.loads((out / "scores" / "writer.json").read_text())
        assert done["step"] == state["step"] and done["run"] == str(args.run.resolve()), "a fill of another checkpoint's read"
        null = pl.read_parquet(out / "scores" / "writer_canon.parquet", columns=["score"])["score"].is_null()
        t = t.filter(null & pl.Series(np.diff(store.sp)[store.rows(t["ik14"])] > 0))
        if t.is_empty():
            fill(out / "scores", np.zeros(0, np.int64), {k: np.zeros(0) for k in ("writer_canon", "writer_prior", "writer_pmi")},
                 {"rows": 0, "queries": 0, "gpu_s": 0.0, "seconds": time.monotonic() - start}, cands_sha)
            print("nothing to fill")
            return
    elif shards > 1:
        t = t.filter((pl.col("qid").rank("dense") - 1) % shards == shard)
    cand = store.rows(t["ik14"])
    qid = t["qid"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    assert len(bounds) - 1 == t["qid"].n_unique(), "the table's rows are not grouped by query"
    if lists in HOLDOUT_READ:
        from casmi.models.aligned.holdout import queries as holdout_queries

        built = json.loads((where / "build.json").read_text())
        assert built["lists_sha256"] == _digest(args.holdout), "the hold-out's candidates were built from another file"
        read = holdout_queries(pack, args.holdout)
        mol_id = dict(read.select("qid", "mol_id").iter_rows())
    else:
        mol_id = dict(read_queries(SPLIT_QUERIES).select("qid", "mol_id").iter_rows())
        read = pack.queries.filter(set="eval")
    by_mol = {int(m): (int(mol), np.asarray(rows, np.int64)) for m, mol, rows in read.select("mol_id", "mol", "spectra").iter_rows()}
    queries = [by_mol.get(int(mol_id[int(q)])) for q in qid[bounds[:-1]]]
    formula = np.zeros((len(t), pack.m_formula.shape[1]), np.int16)
    for g, query in enumerate(queries):
        if query is not None:
            formula[bounds[g]:bounds[g + 1]] = pack.m_formula[query[0]]
    whole = lists in ("bucket", *HOLDOUT_READ)
    kept = ("writer_canon", "writer_prior", "writer_pmi") if lists in HOLDOUT_READ else ("writer_canon",) if whole else SCORES
    reader = ListReader(model, device, prior="writer_prior" in kept)
    with usage.Scope() as scope, torch.inference_mode():
        scores = reader.read(plan(pack, model.config, store, cand, bounds, [q and q[1] for q in queries], formula,
                                  random=RANDOM[lists] > 0),
                             log=lambda m: print(f"{m}, {time.monotonic() - start:.0f}s", flush=True))
    scores = {k: scores[k] for k in kept}
    if args.fill:
        fill(out / "scores", t["row"].to_numpy(), scores, {"rows": len(t), "queries": len(queries), "gpu_s": reader.gpu_s,
                                                          "seconds": time.monotonic() - start, "scope": scope.report()}, cands_sha)
        return
    part = f".shard{shard}of{shards}" if shards > 1 else ""
    for name, x in scores.items():
        t.with_columns(score=pl.Series(x).fill_nan(None)).drop([] if part else ["row"]).write_parquet(
            out / "scores" / f"{name}{part}.parquet")
    record = {"run": str(args.run.resolve()), "step": state["step"], "lists": lists, "rows": len(t), "queries": len(queries),
              "shard": [shard, shards], "cands_sha256": cands_sha,
              "trained_holdout": state.get("holdout"), "holdout_sha256": built["lists_sha256"] if lists in HOLDOUT_READ else None,
              "queries_unscored": sum(q is None or len(q[1]) == 0 for q in queries), "batches": reader.batches,
              "scored_rows": {k: int(np.isfinite(x).sum()) for k, x in scores.items()}, "gpu_s": reader.gpu_s,
              "seconds": time.monotonic() - start, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
              "main": usage.process(), "scope": scope.report()}
    (out / "scores" / f"writer{part}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    if part:
        merge_shards(out / "scores", kept, shards)
    if whole:
        return
    result = w1_report(out, list(SCORES), None)
    (out / "report_writer.json").write_text(json.dumps(result, indent=1) + "\n")
    show(result)
    board(out, result, state["step"], args.run / "tb")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("cands", "respell", "dev", "run"))
    ap.add_argument("--lists", choices=(*CANDS, "proposals"), default="w1", help="cands: which lists' candidates; run: w1, bucket, holdout or proposals")
    ap.add_argument("--run", type=Path, help="run: the writer's run directory (its best.pt)")
    ap.add_argument("--out", type=Path, help="run: where scores/ go (default RUN/<lists>)")
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--holdout", type=Path, default=None, help="--lists holdout|proposals: the hold-out file (default casmi.models.aligned.holdout.NOVEL_Z)")
    ap.add_argument("--store", type=Path, default=None, help="--lists proposals: the proposals' candidate store")
    ap.add_argument("--max-tautomers", type=int, default=None, help="cands: cap the drawing's tautomer enumeration "
                    "(`casmi.core.chem.tautomer_enumerator`; default all)")
    ap.add_argument("--rows", type=Path, default=None, help="cands --lists proposals: the proposals (qid, ik14, smiles, is_true)")
    ap.add_argument("--shard", type=lambda x: tuple(int(v) for v in x.split("/")), default=(0, 1),
                    help="run, whole buckets: K/N, this job's share of the queries (every N-th from the K-th); the "
                         "job that finds every shard written merges them")
    ap.add_argument("--fill", action="store_true", help="run: score only the rows a finished read of this checkpoint "
                    "left null whose candidate now has a spelling (after `respell`), into its files")
    args = ap.parse_args()
    if args.lists in HOLDOUT_READ and args.holdout is None:
        from casmi.models.aligned.holdout import NOVEL_Z

        args.holdout = NOVEL_Z
    if args.stage == "cands":
        assert (args.lists == "proposals") == (args.store is not None) == (args.rows is not None), \
            "cands --lists proposals takes --rows and --store; no other list does"
        cands(args.lists, min(args.workers, 8), args.holdout, args.pack, args.store, args.rows, args.max_tautomers)
    elif args.stage == "respell":
        respell_lists(args.lists)
    else:
        {"dev": dev, "run": run}[args.stage](args)


if __name__ == "__main__":
    main()
