from __future__ import annotations

import argparse
import copy
import math
import mmap
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from casmi.nn.batchbuf import layout, views
from casmi.nn.batchring import TIMELINE, BatchRing, primed
from casmi.nn.cuda_graph import (
    GraphedForward,
    StaticBatch,
    compile_static,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.core.data.domains import DOMAINS
from casmi.core.device import amp_dtype, cuda_autocast
from casmi.models.e2s import graphtable
from casmi.models.inverse.annotate import N_ANN, annotate_keys, formula_counts, ion_deltas
from casmi.models.inverse.atom_masks import ATOM_MASK_BYTES
from casmi.models.inverse.data import (
    FingerprintStore,
    InverseShape,
    MolBatch,
    collate_spectra,
    cross_top,
    fp_cache,
    pack_first_fit,
    pack_spectra,
    spectrum_peaks,
)
from casmi.models.inverse.fragments import (
    N_FRAGMENT_STATS,
    fragment_windows,
    match_alternatives,
    match_fragment_windows,
    match_fragments,
    molecule_fragments,
)
from casmi.models.inverse.model import TOWER_TOKENS, InverseConfig, InverseModel, fragment_atoms
from casmi.core.molgraph import GraphStore, graph_cache
from casmi.core.queries import read_queries
from casmi.core.spectra import SpectrumStore
from casmi.core.structure import featurise

ROOT = Path(__file__).resolve().parents[4]


def load_inverse(ckpt: Path, device, unseen_lib: str = "unknown", own_library: bool = False,
                 domain: str | None = None) -> tuple[InverseModel, dict]:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if state["config"]["model"].get("source_prior"):
        raise ValueError(f"{ckpt} is a source prior: a training-time offset (`priors`), not a scorer")
    model = InverseModel(InverseConfig(**state["config"]["model"]))
    model.load_state_dict(state["model"])
    model.to(device)
    if not model.spec.redirectable:
        if unseen_lib != "unknown" or own_library or domain:
            raise ValueError("a physics-conditioned model takes no library or domain conditioning")
        return model.eval(), state["config"]
    model.spec.condition_unseen_as(unseen_lib)
    if own_library and domain is not None:
        raise ValueError("a domain conditions test spectra; own_library keeps every spectrum's own conditioning")
    if not own_library:
        model.spec.condition_all_as_unseen()
        model.spec.condition_domain_as(model.cfg.serve_domain if domain is None else domain)
    return model.eval(), state["config"]


MOL_CHUNK = 16384


@torch.no_grad()
def embed_rows(model, fps: FingerprintStore, rows: np.ndarray, device) -> torch.Tensor:
    out = []
    for a in range(0, len(rows), MOL_CHUNK):
        with cuda_autocast(device, amp_dtype(device)):
            out.append(model.mol(**fps.gather(rows[a : a + MOL_CHUNK]).to(device)).float())
    return torch.cat(out)


@torch.no_grad()
def embed_spectra(model, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device, chunk: int = 1024) -> torch.Tensor:
    row_len = -(-(1 + max_peaks) // 8) * 8
    out = []
    for a in range(0, len(ids), chunk):
        b = {k: v.to(device) for k, v in collate_spectra(spectra, ids[a : a + chunk].tolist(), max_peaks, row_len).items()}
        with cuda_autocast(device, amp_dtype(device)):
            out.append(model.spec(b).float())
    return torch.cat(out)


def cpu_grant() -> int:
    return len(os.sched_getaffinity(0))


def score_candidates(model, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                     device, block: int = 262144, workers: int | None = None) -> pl.DataFrame:
    assert cands["qid"].is_sorted(), "candidates must be sorted by qid"
    workers = min(cpu_grant(), MAX_WORKERS) if workers is None else workers
    if model.cfg.mol_tower == "graph":
        return score_joint(model, cfg, cands, queries, spectra, device, workers)
    cache = fp_cache()
    cand_mol = cache.rows(cands["smiles"])
    fps = FingerprintStore.cached(cache)

    q = queries.select("qid", "spectra").explode("spectra")
    spec_emb = embed_spectra(model, spectra, q["spectra"].to_numpy(), cfg["max_peaks"], device)
    spec_rows = {qid: torch.tensor(r, device=device) for qid, r in q.with_row_index("row").group_by("qid").agg("row").iter_rows()}
    scale = model.scale().item()
    bounds = cands.with_row_index("i").group_by("qid", maintain_order=True).agg(
        pl.col("i").min().alias("lo"), (pl.col("i").max() + 1).alias("hi"))
    mean = torch.empty(len(cands), dtype=torch.float32, device=device)
    mx = torch.empty(len(cands), dtype=torch.float32, device=device)
    pending: list[tuple[int, int, int]] = []

    def flush() -> None:
        a, b = pending[0][1], pending[-1][2]
        uniq, inv = np.unique(cand_mol[a:b], return_inverse=True)
        emb = embed_rows(model, fps, uniq, device)[torch.from_numpy(inv).to(device)]
        for qid, lo, hi in pending:
            sc = scale * emb[lo - a : hi - a] @ spec_emb[spec_rows[qid]].T
            mean[lo:hi] = sc.mean(1)
            mx[lo:hi] = sc.amax(1)
        pending.clear()

    for qid, lo, hi in tqdm(bounds.iter_rows(), total=bounds.height, desc="inverse scores"):
        if pending and hi - pending[0][1] > block:
            flush()
        pending.append((qid, lo, hi))
    if pending:
        flush()
    return cands.select("qid", "ik14").with_columns(pl.Series("inv_mean", mean.cpu().numpy()),
                                                    pl.Series("inv_max", mx.cpu().numpy()))


MOL_CHUNK = 4096
GRAPH_ROWS = 1024
GRAPH_ROW_LEN = 136
MOL_ENTRIES = MOL_CHUNK * 320
PAIR_CHUNK = 4096
BLOCK_CANDS = 16384
PART_PAIR_CHUNKS = 2
WINDOW_BLOCKS = 16
TABLE_PIECE = 4 << 20
MAX_WORKERS = 16


TOWER_SHAPE = InverseShape(spectra=1, rows=1, row_len=8, peaks=1, mols=MOL_CHUNK + 1, entries=MOL_ENTRIES, ce_values=1,
                           graph_rows=GRAPH_ROWS, graph_row_len=GRAPH_ROW_LEN)


def chunk_plan(shape: InverseShape, tokens: np.ndarray, entries: np.ndarray) -> np.ndarray:
    bounds, a = [0], 0
    while a < len(tokens):
        b = min(a + shape.mols - 1, len(tokens))
        b = a + max(1, min(np.searchsorted(np.cumsum(tokens[a:b]), shape.graph_rows * shape.graph_row_len, side="right"),
                           np.searchsorted(np.cumsum(entries[a:b]), shape.entries, side="right")))
        while (pack_first_fit(tokens[a:b], shape.graph_row_len, shape.graph_rows)[0] < 0).any():
            b = a + max(1, (b - a) * 15 // 16)
        bounds.append(b)
        a = b
    return np.array(bounds, np.int64)


def collate_chunk(shape: InverseShape, fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray,
                  graph_rows: np.ndarray, out: np.ndarray | None = None) -> torch.Tensor:
    buf, dropped = shape.collate(None, [], MolBatch(fps.gather(fp_rows), np.arange(len(fp_rows)), None, graphs, graph_rows),
                                 out=out)
    assert dropped == 0
    return buf


def molecule_chunks(shape: InverseShape, fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray,
                    graph_rows: np.ndarray) -> list[tuple[torch.Tensor, int]]:
    bounds = chunk_plan(shape, graphs.atoms(graph_rows) + 1, fps.lengths(fp_rows))
    return [(collate_chunk(shape, fps, graphs, fp_rows[a:b], graph_rows[a:b]), b - a) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


TOWER, PAIRS = 0, 1


class Part(NamedTuple):
    block: int
    kind: int
    lo: int
    hi: int
    first: bool
    last: bool
    mols: int
    pairs: int


def pair_indices(cand_pairs: np.ndarray, cand_spec_lo: np.ndarray, lo: int = 0,
                 hi: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    ends = np.cumsum(cand_pairs)
    k = np.arange(lo, int(ends[-1]) if hi is None else hi)
    pair_cand = np.searchsorted(ends, k, side="right")
    return pair_cand, cand_spec_lo[pair_cand] + k - (ends - cand_pairs)[pair_cand]


def device_pair_indices(cand_pairs: torch.Tensor, cand_spec_lo: torch.Tensor,
                        pairs: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.arange(len(cand_pairs), device=cand_pairs.device)
    pair_cand = torch.repeat_interleave(rows, cand_pairs, output_size=pairs)
    starts = torch.cumsum(cand_pairs, 0) - cand_pairs
    k = torch.arange(pairs, device=cand_pairs.device)
    return pair_cand, cand_spec_lo[pair_cand] + k - starts[pair_cand]


@dataclass(frozen=True)
class MoleculeTable:
    fps: FingerprintStore
    graphs: GraphStore
    fp_rows: np.ndarray
    graph_rows: np.ndarray

    @staticmethod
    def columns(fps: FingerprintStore, graphs: GraphStore) -> tuple[dict, dict]:
        fp = {"idx": (fps.idx, fps.off)} | ({} if fps.val is None else {"val": (fps.val, fps.off)})
        return fp, {"data": (graphs.data, graphs.off)}

    @classmethod
    def nbytes(cls, fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray, graph_rows: np.ndarray) -> int:
        fp, graph = cls.columns(fps, graphs)
        fp_rows, graph_rows = np.unique(fp_rows), np.unique(graph_rows)
        shared = 8 * (len(fp_rows) + 1) * (len(fp) - 1)
        return graphtable.csr_bytes(fp, fp_rows) - shared + graphtable.csr_bytes(graph, graph_rows)

    @classmethod
    def read(cls, fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray, graph_rows: np.ndarray,
             threads: int = graphtable.THREADS) -> MoleculeTable:
        fp_rows, graph_rows = np.unique(fp_rows), np.unique(graph_rows)
        fp, graph = cls.columns(fps, graphs)
        fv, fo = graphtable.csr_window(fp, fp_rows, threads=threads, piece=TABLE_PIECE)
        gv, go = graphtable.csr_window(graph, graph_rows, threads=threads, piece=TABLE_PIECE)
        _released([x for x, _ in (*fp.values(), *graph.values())])
        arrays = [*fv.values(), *fo.values(), *gv.values(), *go.values(), fp_rows, graph_rows]
        for array in arrays:
            array.setflags(write=False)
        return cls(FingerprintStore(fv["idx"], fv.get("val"), fo["idx"]), GraphStore(gv["data"], go["data"]),
                   fp_rows, graph_rows)

    def at(self, fp_rows: np.ndarray, graph_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.searchsorted(self.fp_rows, fp_rows), np.searchsorted(self.graph_rows, graph_rows)


def _released(maps: list[np.ndarray]) -> None:
    for x in maps:
        mapped = getattr(x, "_mmap", None)
        if isinstance(x, np.memmap) and mapped is not None and x.mode == "r" and not mapped.closed:
            mapped.madvise(mmap.MADV_DONTNEED)
            mapped.madvise(mmap.MADV_NORMAL)


@dataclass
class BlockPlan:
    cand: np.ndarray
    uniq: np.ndarray
    fp_rows: np.ndarray
    cand_mol: np.ndarray
    n_spec: np.ndarray
    bounds: np.ndarray
    fps: FingerprintStore
    graphs: GraphStore
    fp_at: np.ndarray
    graph_at: np.ndarray


class JointBlocks:
    table = False
    pair_fill: Callable[[Part, dict], None] | None = None
    PLAN_ARRAYS = ("order", "spec_lo", "spec_hi", "formula_id", "key_code", "ann")

    def __init__(self, cands: pl.DataFrame, spec_lo: np.ndarray, spec_hi: np.ndarray, spec_mz: list[np.ndarray],
                 spec_deltas: np.ndarray, spec_prec: np.ndarray, cross_peaks: int, fragment_cuts: int = 0,
                 fragment_alternatives: int = 0, *, mapped=None, prepare_windows: bool = True):
        if mapped is None:
            fp_c, g_c = fp_cache(), graph_cache()
            rows = featurise.ensure(cands["smiles"], {"fp": fp_c, "molgraph": g_c}, workers=20)
            self.fp_row, self.graph_row = rows["fp"], rows["molgraph"]
            self.fps, self.graphs = FingerprintStore.cached(fp_c), GraphStore.cached(g_c)
        else:
            self.fp_row, self.graph_row, self.fps, self.graphs = mapped
        if fragment_alternatives and not 1 <= fragment_alternatives <= np.iinfo(np.int16).max:
            raise ValueError("alternative capacity must fit positive int16")
        self.order = np.argsort(self.graph_row, kind="stable")
        self.spec_lo, self.spec_hi = spec_lo.astype(np.int64), spec_hi.astype(np.int64)
        self.spec_deltas = spec_deltas
        self.cross_peaks, self.fragment_cuts = cross_peaks, fragment_cuts
        self.fragment_alternatives = fragment_alternatives
        self.query_mz = np.zeros((len(spec_mz), 1 + cross_peaks))
        self.query_n = np.array([1 + len(m) for m in spec_mz], np.int64)
        for k, m in enumerate(spec_mz):
            self.query_mz[k, 0], self.query_mz[k, 1 : 1 + len(m)] = spec_prec[k], m
        self.match_windows = (fragment_windows(self.query_mz, self.query_n, spec_deltas)
                              if fragment_cuts and prepare_windows else None)
        if cross_peaks:
            codes, formula_id = np.unique(cands["formula"].to_numpy(), return_inverse=True)
            self.formula_id, self.n_formulas = formula_id.astype(np.int64), len(codes)
            spans = (pl.DataFrame({"lo": self.spec_lo, "hi": self.spec_hi, "f": self.formula_id}).unique()
                     .select(pl.int_ranges("lo", "hi").alias("s"), "f").explode("s"))
            key_spec, key_formula = spans["s"].to_numpy().astype(np.int64), spans["f"].to_numpy()
            self.key_code = np.sort(key_spec * self.n_formulas + key_formula)
            key_spec, key_formula = self.key_code // self.n_formulas, self.key_code % self.n_formulas
            self.ann = np.zeros((len(self.key_code), 1 + cross_peaks, N_ANN), np.int16)
            annotate_keys(formula_counts(codes.tolist()), self.query_mz[:, 0].copy(), self.query_mz[:, 1:].copy(),
                          self.query_n - 1, spec_deltas, key_spec, key_formula, self.ann)
        self._initialize_plan(cands.height)

    @classmethod
    def from_pair_tape(cls, mapped, arrays: dict[str, np.ndarray], n_formulas: int, recipe: dict,
                       fill: Callable[[Part, dict], None]) -> JointBlocks:
        self = cls.__new__(cls)
        self.fp_row, self.graph_row, self.fps, self.graphs = mapped
        for name in cls.PLAN_ARRAYS:
            setattr(self, name, arrays[name])
        self.n_formulas = n_formulas
        self.cross_peaks, self.fragment_cuts = recipe["cross_peaks"], recipe["fragment_cuts"]
        self.fragment_alternatives = recipe["fragment_alternatives"]
        self.pair_fill, self.match_windows = fill, None
        self._initialize_plan(len(self.order))
        return self

    def _initialize_plan(self, n: int) -> None:
        self.shape = TOWER_SHAPE
        self.blocks = [(a, min(a + BLOCK_CANDS, n)) for a in range(0, n, BLOCK_CANDS)]
        self.windows = [range(a, min(a + WINDOW_BLOCKS, len(self.blocks)))
                        for a in range(0, len(self.blocks), WINDOW_BLOCKS)]
        self.plans: dict[int, BlockPlan] = {}
        self.planned: dict[int, range] = {}
        self.parts: list[Part] = []
        self.layouts: list[tuple[dict, int]] = []
        self.tables: list[dict] = []
        self.warmed = False

    def __len__(self) -> int:
        return len(self.blocks)

    @property
    def evidence(self) -> bool:
        return bool(self.fragment_cuts and self.cross_peaks)

    def plan(self, window: int, threads: int = 1) -> range:
        if window in self.planned:
            return self.planned[window]
        blocks = self.windows[window]
        table = self._table(window, threads) if self.table and len(blocks) else None
        with ThreadPoolExecutor(max(1, min(threads, len(blocks), cpu_grant()))) as pool:
            plans = list(pool.map(lambda i: self._plan(i, table), blocks))
        lo = len(self.parts)
        for i, p in zip(blocks, plans, strict=True):
            self.plans[i] = p
            for part in self._parts(i, p):
                self.parts.append(part)
                self.layouts.append(layout(self._fields(part, p)))
        if plans and not self.warmed:
            self._warm(plans[0])
            self.warmed = True
        self.planned[window] = range(lo, len(self.parts))
        return self.planned[window]

    def _table(self, window: int, threads: int) -> MoleculeTable:
        blocks = self.windows[window]
        cand = self.order[self.blocks[blocks[0]][0] : self.blocks[blocks[-1]][1]]
        started = time.perf_counter()
        table = MoleculeTable.read(self.fps, self.graphs, self.fp_row[cand], self.graph_row[cand],
                                   max(1, min(threads, cpu_grant(), graphtable.THREADS)))
        self.tables.append({"window": window, "fp_rows": len(table.fp_rows), "graph_rows": len(table.graph_rows),
                            "bytes": sum(int(a.nbytes) for s in (table.fps, table.graphs) for a in vars(s).values()
                                         if a is not None),
                            "seconds": time.perf_counter() - started})
        return table

    def _plan(self, i: int, table: MoleculeTable | None = None) -> BlockPlan:
        lo, hi = self.blocks[i]
        cand = self.order[lo:hi]
        uniq, first, cand_mol = np.unique(self.graph_row[cand], return_index=True, return_inverse=True)
        fp_rows = self.fp_row[cand][first]
        fps, graphs, (fp_at, graph_at) = ((self.fps, self.graphs, (fp_rows, uniq)) if table is None
                                          else (table.fps, table.graphs, table.at(fp_rows, uniq)))
        bounds = chunk_plan(self.shape, graphs.atoms(graph_at) + 1, fps.lengths(fp_at))
        return BlockPlan(cand, uniq, fp_rows, cand_mol.reshape(-1).astype(np.int64),
                         self.spec_hi[cand] - self.spec_lo[cand], bounds, fps, graphs, fp_at, graph_at)

    def _parts(self, i: int, p: BlockPlan) -> list[Part]:
        P, n_mols, k = int(p.n_spec.sum()), len(p.uniq), len(p.bounds) - 1
        per = PART_PAIR_CHUNKS * PAIR_CHUNK
        ranges = [(a, min(a + per, P)) for a in range(0, P, per)] if self.evidence else []
        return ([Part(i, TOWER, int(p.bounds[r]), int(p.bounds[r + 1]), r == 0, r == k - 1 and not ranges, n_mols, P)
                 for r in range(k)]
                + [Part(i, PAIRS, a, b, False, r == len(ranges) - 1, n_mols, P) for r, (a, b) in enumerate(ranges)])

    def _pairs(self, p: BlockPlan, lo: int = 0, hi: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        return pair_indices(p.n_spec, self.spec_lo[p.cand], lo, hi)

    def pair_ann(self, cand: np.ndarray, pair_cand: np.ndarray, pair_spec: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.key_code, pair_spec * self.n_formulas + self.formula_id[cand][pair_cand])

    def _evidence_fields(self, pairs: int) -> dict:
        P, L = pairs, 1 + self.cross_peaks
        out = {"frag": (np.uint8, (P, L)), "fmask": (np.int64, (P, L, 2)), "fstat": (np.float32, (P, L, N_FRAGMENT_STATS))}
        if self.fragment_alternatives:
            A = self.fragment_alternatives
            out |= {"alt_query": (np.int16, (P, A)), "alt_code": (np.uint8, (P, A)),
                    "alt_mask": (np.uint8, (P, A, ATOM_MASK_BYTES)), "alt_error": (np.float32, (P, A))}
        return out

    def _fields(self, part: Part, p: BlockPlan) -> dict:
        if part.kind == PAIRS:
            return self._evidence_fields(part.hi - part.lo)
        out = {"chunk": (np.uint8, (TOWER_SHAPE.layout()[1],))}
        if part.first:
            n = len(p.cand)
            out |= {"cand": (np.int64, (n,)), "cand_mol": (np.int64, (n,)), "cand_pairs": (np.int64, (n,)),
                    "cand_spec_lo": (np.int64, (n,))}
            if self.cross_peaks:
                out["cand_formula"] = (np.int64, (n,))
        return out

    def fill(self, j: int, buf: np.ndarray) -> None:
        part = self.parts[j]
        self._fill(part, self.plans[part.block], views(buf, self.layouts[j][0]))

    def _fill(self, part: Part, p: BlockPlan, v: dict) -> None:
        if part.kind == TOWER:
            a, b = part.lo, part.hi
            collate_chunk(self.shape, p.fps, p.graphs, p.fp_at[a:b], p.graph_at[a:b], out=v["chunk"])
            if part.first:
                v["cand"][:], v["cand_mol"][:], v["cand_pairs"][:] = p.cand, p.cand_mol, p.n_spec
                v["cand_spec_lo"][:] = self.spec_lo[p.cand]
                if self.cross_peaks:
                    v["cand_formula"][:] = self.formula_id[p.cand]
            return
        if self.pair_fill is None:
            pair_cand, pair_spec = self._pairs(p, part.lo, part.hi)
            self._evidence(p, p.cand_mol[pair_cand], pair_spec, v)
        else:
            self.pair_fill(part, v)

    def _evidence(self, p: BlockPlan, pair_mol: np.ndarray, pair_spec: np.ndarray, v: dict) -> None:
        local, pair_mol = np.unique(pair_mol, return_inverse=True)
        pair_mol = pair_mol.reshape(-1).astype(np.int64)
        frags = molecule_fragments(*p.graphs.gather(p.graph_at[local]), self.fragment_cuts)
        code, mask, stat = v["frag"], v["fmask"].view(np.uint64), v["fstat"]
        if self.match_windows is None:
            match_fragments(*frags, pair_mol, pair_spec, self.query_mz, self.query_n, self.spec_deltas, code, mask, stat)
        else:
            match_fragment_windows(*frags, pair_mol, pair_spec, self.query_n, *self.match_windows, code, mask, stat)
        if self.fragment_alternatives:
            P, A = len(pair_mol), self.fragment_alternatives
            v["alt_query"][:] = -1
            match_alternatives(*frags, pair_mol, pair_spec, self.query_mz, self.query_n, self.spec_deltas,
                               v["alt_query"], v["alt_code"], v["alt_mask"].view(np.uint64).reshape(P, A, 2),
                               v["alt_error"], np.zeros((P, 1 + self.cross_peaks), np.int32))

    def _warm(self, p: BlockPlan) -> None:
        collate_chunk(self.shape, p.fps, p.graphs, p.fp_at[:1], p.graph_at[:1],
                      out=np.zeros(TOWER_SHAPE.layout()[1], np.uint8))
        if self.fragment_cuts and self.pair_fill is None:
            lay, nbytes = layout(self._evidence_fields(1))
            pair_cand, pair_spec = self._pairs(p, 0, 1)
            self._evidence(p, p.cand_mol[pair_cand], pair_spec, views(np.zeros(nbytes, np.uint8), lay))

    def item(self, j: int, buf: torch.Tensor) -> dict[str, torch.Tensor]:
        return views(buf, self.layouts[j][0])

    def _collate(self, part: Part, p: BlockPlan) -> dict[str, torch.Tensor]:
        lay, nbytes = layout(self._fields(part, p))
        buf = np.zeros(nbytes, np.uint8)
        self._fill(part, p, views(buf, lay))
        return views(torch.from_numpy(buf), lay)

    def __getitem__(self, i: int) -> dict:
        p = self._plan(i)
        parts = [(part, self._collate(part, p)) for part in self._parts(i, p)]
        pair_cand, pair_spec = self._pairs(p)
        item = {"index": i, "chunks": [(f["chunk"], part.hi - part.lo) for part, f in parts if part.kind == TOWER],
                "cand": torch.from_numpy(p.cand), "cand_mol": torch.from_numpy(p.cand_mol),
                "pair_cand": torch.from_numpy(pair_cand), "pair_spec": torch.from_numpy(pair_spec)}
        if self.cross_peaks:
            item["pair_ann"] = torch.from_numpy(self.pair_ann(p.cand, pair_cand, pair_spec))
        if not self.fragment_cuts:
            return item
        if self.evidence:
            evidence = [f for part, f in parts if part.kind == PAIRS]
            fields = {k: torch.cat([f[k] for f in evidence]) for k in evidence[0]}
        else:
            lay, nbytes = layout(self._evidence_fields(len(item["pair_cand"])))
            fields = views(torch.zeros(nbytes, dtype=torch.uint8), lay)
            self._evidence(p, p.cand_mol[pair_cand], pair_spec, {k: t.numpy() for k, t in fields.items()})
        item |= {k: fields[k] for k in ("frag", "fmask", "fstat")}
        if self.fragment_alternatives:
            item["alternatives"] = {k[4:]: t for k, t in fields.items() if k.startswith("alt_")}
        return item

    def uploads(self, workers: int, device: torch.device) -> Iterator[tuple[Part, dict, dict]]:
        return primed(self._uploads(max(1, workers), torch.device(device)))

    def _ring(self, window: int, workers: int, device: torch.device):
        parts = self.plan(window, workers)
        sizes = np.array([self.layouts[j][1] for j in parts], np.int64)
        ring = BatchRing(sizes, lambda j, buf, lo=parts.start: self.fill(lo + j, buf),
                         max(1, min(workers, len(parts), cpu_grant())), device)
        items = ring.uploads()
        for i in self.windows[window]:
            self.plans.pop(i, None)
        return parts, ring, items

    def _uploads(self, workers: int, device: torch.device):
        self.waited, self.timeline = 0.0, {k: np.zeros(0) for k in TIMELINE}
        rings = [self._ring(0, workers, device)] if self.windows else []
        planner = ThreadPoolExecutor(1)
        try:
            yield None
            for k, window in enumerate(self.windows):
                parts, ring, items = rings[0]
                ahead = planner.submit(self.plan, k + 1, workers) if k + 1 < len(self.windows) else None
                try:
                    for j, host, buf in items:
                        g = parts.start + j
                        part = self.parts[g]
                        if ahead is not None and part.block == window[-1] and ahead.done():
                            ahead.result()
                            rings.append(self._ring(k + 1, workers, device))
                            ahead = None
                        yield part, self.item(g, host), self.item(g, buf)
                finally:
                    items.close()
                    self.waited += ring.waited
                    self.timeline = {k: np.concatenate([self.timeline[k], v]) for k, v in ring.timeline().items()}
                if ahead is not None:
                    ahead.result()
                    rings.append(self._ring(k + 1, workers, device))
                rings.pop(0)
        finally:
            for _, _, items in rings:
                items.close()
            planner.shutdown(cancel_futures=True)
            self.plans.clear()


def block_parts(blocks, device) -> Iterator[tuple[Part, dict, dict]]:
    per = PART_PAIR_CHUNKS * PAIR_CHUNK
    for i in range(len(blocks)):
        item = blocks[i]
        P, n_mols = len(item["pair_cand"]), sum(int(c) for _, c in item["chunks"])
        ranges = [(a, min(a + per, P)) for a in range(0, P, per)] if "frag" in item and "pair_ann" in item else []
        a = 0
        for r, (chunk, c) in enumerate(item["chunks"]):
            fields = {"chunk": chunk}
            if r == 0:
                fields |= {k: item[k] for k in ("cand", "cand_mol", "pair_ann") if k in item}
                fields["cand_pairs"] = torch.bincount(item["pair_cand"], minlength=len(item["cand"]))
                fields["cand_spec_lo"] = item["pair_spec"][torch.cumsum(fields["cand_pairs"], 0) - fields["cand_pairs"]]
            part = Part(i, TOWER, a, a + int(c), r == 0, r == len(item["chunks"]) - 1 and not ranges, n_mols, P)
            yield part, fields, {k: t.to(device, non_blocking=True) for k, t in fields.items()}
            a += int(c)
        evidence = {k: item[k] for k in ("frag", "fmask", "fstat") if k in item}
        evidence |= {f"alt_{k}": t for k, t in item.get("alternatives", {}).items() if k != "count"}
        for r, (lo, hi) in enumerate(ranges):
            fields = {k: t[lo:hi] for k, t in evidence.items()}
            yield (Part(i, PAIRS, lo, hi, False, r == len(ranges) - 1, n_mols, P), fields,
                   {k: t.to(device, non_blocking=True) for k, t in fields.items()})


@dataclass
class PreparedJointChunk:
    owner: object
    cands: pl.DataFrame
    queries: pl.DataFrame
    blocks: JointBlocks
    spec_ids: np.ndarray
    items: Iterator
    preparation_seconds: float
    consumed: bool = False


class JointScoringContext:
    def __init__(self, model, cfg, cands, spectra, device, workers=2, capture=True, *, mapped_rows=None, max_candidates=16384, max_spectra=2048):
        started = time.perf_counter()
        self.model, self.cfg, self.cands = model, copy.deepcopy(cfg), cands
        self.dtype = amp_dtype(device)
        self.max_candidates, self.max_spectra = max_candidates, max_spectra
        self.spectra, self.device, self.capture = spectra, device, capture
        self.workers = max(1, workers)
        fp_c, g_c = fp_cache(), graph_cache()
        if mapped_rows is None:
            rows = featurise.ensure(cands["smiles"], {"fp": fp_c, "molgraph": g_c}, workers=20)
            self.fp_rows, self.graph_rows = rows["fp"], rows["molgraph"]
        else:
            self.fp_rows, self.graph_rows = mapped_rows
            for rows in mapped_rows:
                if rows.shape != (len(cands),) or rows.dtype.kind not in "iu" or (rows < 0).any():
                    raise ValueError("precomputed cache rows must match the complete candidate population")
        self.fps, self.graphs = FingerprintStore.cached(fp_c), GraphStore.cached(g_c)
        if (self.fp_rows >= len(self.fps)).any() or (self.graph_rows >= len(self.graphs)).any():
            raise ValueError("precomputed cache rows exceed the available cache stores")
        self.unique_graphs = len(np.unique(self.graph_rows)) if mapped_rows is None else None
        self.pending = []
        self.closed = False
        self.last_timings = {}
        self.setup_seconds = time.perf_counter() - started

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        for prepared in self.pending:
            prepared.items.close()
        self.pending = []
        self.closed = True

    def prepare(self, candidate_rows, queries):
        if self.closed:
            raise RuntimeError("scoring context is closed")
        self.pending = [p for p in self.pending if not p.consumed]
        if len(self.pending) >= 2:
            raise RuntimeError("only one lookahead chunk may be prepared")
        started = time.perf_counter()
        rows = np.asarray(candidate_rows)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or (rows < 0).any() or (rows >= len(self.cands)).any():
            raise ValueError("candidate rows must be in-range integer indices")
        if len(rows) > self.max_candidates:
            raise ValueError("chunk exceeds the bounded candidate capacity")
        cands = self.cands[rows]
        q = queries.select("qid", "spectra").explode("spectra").with_row_index("row")
        ids = q["spectra"].to_numpy()
        if len(ids) > self.max_spectra:
            raise ValueError("chunk exceeds the bounded spectrum capacity")
        span = q.group_by("qid").agg(pl.col("row").min().alias("lo"), (pl.col("row").max()+1).alias("hi"))
        spans = cands.select("qid").join(span, on="qid", how="left", maintain_order="left")
        if spans["lo"].null_count():
            raise ValueError("candidates of queries without spectra")
        adduct_ids = self.spectra.adduct_id[ids]
        if (adduct_ids < 0).any():
            raise ValueError("spectra of unknown adducts cannot be annotated")
        adducts = self.spectra.adducts
        deltas = np.stack([ion_deltas(int(adducts.charge[a]), float(adducts.carrier_mass[a])) for a in adduct_ids])
        cross = self.model.cfg.cross_peaks if self.model.cross is not None else 0
        mzs = []
        for i in ids:
            mz, intensity = spectrum_peaks(self.spectra, int(i), self.cfg["max_peaks"])
            mzs.append(mz[cross_top(intensity, cross)] if cross else mz[:0])
        blocks = JointBlocks(cands, spans["lo"].to_numpy(), spans["hi"].to_numpy(), mzs, deltas,
                             self.spectra.precursor_mz[ids], cross, self.model.cfg.fragment_cuts,
                             self.model.cfg.fragment_alternatives,
                             mapped=(self.fp_rows[rows], self.graph_rows[rows], self.fps, self.graphs))
        workers = max(1, min(self.workers, cpu_grant() // 2))
        prepared = PreparedJointChunk(self, cands, queries, blocks, ids, blocks.uploads(workers, self.device),
                                      time.perf_counter()-started)
        self.pending.append(prepared)
        return prepared

    @torch.no_grad()
    def score(self, prepared, pair_sink=None, pair_skip=None, reduce=False):
        if self.closed or prepared.owner is not self or prepared.consumed:
            raise ValueError("prepared chunk is closed, consumed, or belongs to another context")
        if not reduce and pair_sink is None:
            raise ValueError("sink-only scoring requires a pair sink")
        try:
            return score_joint(self.model, self.cfg, prepared.cands, prepared.queries, self.spectra,
                               self.device, 0, pair_sink, pair_skip, self.capture,
                               prepared=prepared, context=self, reduce=reduce)
        finally:
            prepared.consumed = True
            prepared.items.close()


class TensorShape:
    def __init__(self, specs: dict[str, tuple[torch.dtype, tuple[int, ...]]]):
        self.specs = specs
        self.lay, self.nbytes = layout({k: (np.uint8, (math.prod(s) * d.itemsize,)) for k, (d, s) in specs.items()})

    def layout(self) -> tuple[dict, int]:
        return self.lay, self.nbytes

    def views(self, buf: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = views(buf, self.lay)
        return {k: raw[k].view(d).view(s) for k, (d, s) in self.specs.items()}


class _Body(torch.nn.Module):
    def __init__(self, model: InverseModel, dtype: torch.dtype):
        super().__init__()
        self.model, self.dtype = model, dtype
        self.training = False

    def train(self, mode: bool = True):
        self.training = mode
        return self

    def _static_forward(self):
        return self.body, lambda batch, amp_dtype=None: None


class TowerBody(_Body):
    def body(self, batch):
        with cuda_autocast(next(iter(batch.values())).device, self.dtype):
            emb, states, valid = self.model.molecules(batch)
        return emb.float(), states, valid


class PairBody(_Body):
    def __init__(self, model: InverseModel, dtype: torch.dtype, return_state: bool):
        super().__init__(model, dtype)
        self.return_state = return_state

    def body(self, b):
        cross = self.model.cross
        atoms = fragment_atoms(b["fmask"]) if "fmask" in b else None
        alt = {k[4:]: v for k, v in b.items() if k.startswith("alt_")} or None
        with cuda_autocast(b["qs"].device, self.dtype):
            x = cross.queries(b["qs"], b["ann"], b.get("frag"), b.get("fstat"))
            x_valid = torch.arange(b["qs"].shape[1], device=b["qs"].device) < b["x_len"][:, None]
            return cross(x, x_valid, b["kv"], b["kv_valid"], atoms, alt, return_state=self.return_state)


class SpectrumBody(_Body):
    def body(self, batch):
        with cuda_autocast(next(iter(batch.values())).device, self.dtype):
            return self.model.spec.encode(batch)


class JointFunctions:
    def __init__(self, model: InverseModel, dtype: torch.dtype, return_state: bool, capture: bool):
        self.model, self.dtype, self.capture = model, dtype, capture
        self.bodies = {"molecules": TowerBody(model, dtype)}
        if model.cross is not None:
            self.bodies["pairs"] = PairBody(model, dtype, return_state)
        if capture:
            self.bodies["spectrum"] = SpectrumBody(model, dtype)
        shapes = 1
        self.compiled = {k: compile_static(body, variants=2 * shapes, fullgraph=True) for k, body in self.bodies.items()}
        self.graphs: dict[str, tuple[GraphedForward, dict | None]] = {}
        self.pool = torch.cuda.graph_pool_handle() if capture else None

    def _graph(self, name: str, shape, specs: dict | None = None) -> GraphedForward:
        if name not in self.graphs:
            batch = StaticBatch(shape, next(self.model.parameters()).device)
            self.graphs[name] = GraphedForward(self.bodies[name], self.compiled[name], batch, self.dtype,
                                               pool=lambda: self.pool), specs
        graph, made = self.graphs[name]
        if made != specs:
            raise ValueError(f"the captured {name} call's inputs changed: {made}, then {specs}")
        return graph

    def molecules(self, buf: torch.Tensor):
        if not self.capture:
            return self.compiled["molecules"](TOWER_SHAPE.views(buf))
        return self._graph("molecules", TOWER_SHAPE)(buf)

    def pairs(self, sources: dict[str, tuple[torch.Tensor, torch.Tensor]]):
        if not self.capture:
            return self.compiled["pairs"]({k: t[i] for k, (t, i) in sources.items()})
        specs = {k: (t.dtype, (len(i), *t.shape[1:])) for k, (t, i) in sources.items()}
        graph = self._graph("pairs", TensorShape(specs), specs)
        for k, (t, i) in sources.items():
            torch.index_select(t, 0, i, out=graph.batch.views[k])
        return graph(None)

    def spectrum(self, packed: dict[str, np.ndarray]):
        tensors = {k: torch.from_numpy(v) for k, v in packed.items()}
        specs = {k: (t.dtype, tuple(t.shape)) for k, t in tensors.items()}
        shape = TensorShape(specs)
        host = torch.empty(shape.nbytes, dtype=torch.uint8)
        for k, v in shape.views(host).items():
            v.copy_(tensors[k])
        return self._graph("spectrum", shape, specs)(host)


def joint_functions(model: InverseModel, dtype, return_state: bool, capture: bool) -> JointFunctions:
    cache = model.__dict__.setdefault("_joint_functions", {})
    key = (dtype, return_state, capture)
    if key not in cache:
        cache[key] = JointFunctions(model, dtype, return_state, capture)
    return cache[key]


@torch.no_grad()
def encode_query_spectra(model: InverseModel, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device,
                         chunk: int = 1024, encoder=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray]]:
    Q = model.cfg.cross_peaks if model.cross is not None else 0
    row_len = -(-(1 + max_peaks) // 8) * 8
    embs, states, lens, mzs = [], [], [], []
    for a in range(0, len(ids), chunk):
        part = ids[a : a + chunk].tolist()
        if encoder is None:
            b = {k: v.to(device) for k, v in collate_spectra(spectra, part, max_peaks, row_len).items()}
            with cuda_autocast(device, amp_dtype(device)):
                emb, tokens = model.spec.encode(b)
            embs.append(emb.float())
            spec_tok = b["spec_tok"][:len(part)].cpu().numpy() if Q else None
        else:
            padded = part + [part[-1]] * (chunk - len(part))
            packed = pack_spectra(spectra, padded, max_peaks, row_len, rows=chunk)
            emb, tokens = encoder(packed)
            embs.append(emb[:len(part)].float().clone())
            spec_tok = packed["spec_tok"][:len(part)]
        if not Q:
            continue
        x_tok = np.repeat(spec_tok[:, None], 1 + Q, 1)
        for k, s in enumerate(part):
            m, inten = spectrum_peaks(spectra, s, max_peaks)
            top = cross_top(inten, Q)
            x_tok[k, 1 : 1 + len(top)] += 1 + top
            lens.append(1 + len(top))
            mzs.append(m[top])
        states.append(tokens[torch.from_numpy(x_tok).to(device)])
    if not Q:
        return torch.cat(embs), None, None, []
    return torch.cat(embs), torch.cat(states), torch.tensor(lens, device=device, dtype=torch.int16), mzs


def joint_inputs(cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore, max_peaks: int,
                 cross_peaks: int, fragment_cuts: int, fragment_alternatives: int, *, mapped=None
                 ) -> tuple[JointBlocks, np.ndarray]:
    q = queries.select("qid", "spectra").explode("spectra").with_row_index("row")
    spec_ids = q["spectra"].to_numpy()
    spec_mz = []
    for sid in spec_ids:
        mz, intensity = spectrum_peaks(spectra, int(sid), max_peaks)
        spec_mz.append(mz[cross_top(intensity, cross_peaks)] if cross_peaks else mz[:0])
    span = q.group_by("qid").agg(pl.col("row").min().alias("lo"), (pl.col("row").max() + 1).alias("hi"))
    per_cand = cands.select("qid").join(span, on="qid", how="left", maintain_order="left")
    assert per_cand["lo"].null_count() == 0, "candidates of queries without spectra"
    adducts = spectra.adducts
    assert (spectra.adduct_id[spec_ids] >= 0).all(), "spectra of unknown adducts cannot be annotated"
    deltas = np.stack([ion_deltas(int(adducts.charge[a]), float(adducts.carrier_mass[a]))
                       for a in spectra.adduct_id[spec_ids]])
    blocks = JointBlocks(cands, per_cand["lo"].to_numpy(), per_cand["hi"].to_numpy(), spec_mz, deltas,
                         spectra.precursor_mz[spec_ids], cross_peaks, fragment_cuts, fragment_alternatives, mapped=mapped)
    return blocks, spec_ids


@torch.no_grad()
def score_joint(model: InverseModel, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                device, workers: int, pair_sink=None, pair_skip=None, capture: bool = False, *,
                prepared=None, context=None, reduce: bool = True,
                domains: tuple[str, ...] | None = None, mapped=None) -> pl.DataFrame | None:
    if pair_skip is not None and pair_sink is None:
        raise ValueError("block skipping is only valid for a resumable evidence sink")
    if domains is not None and (pair_sink is not None or not reduce or not domains):
        raise ValueError("domain-conditioned scoring reduces to columns; it has no pair sink")
    device = torch.device(device)
    cross = model.cross is not None
    capture = capture and device.type == "cuda"
    fns = joint_functions(model, context.dtype if context else amp_dtype(device), pair_sink is not None, capture)
    started = time.perf_counter()
    gpu_intervals = {"spectrum": [], "molecule": [], "pair": []}
    def begin_phase(name):
        if context is None:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event
    def end_phase(name, begin):
        if begin is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            gpu_intervals[name].append((begin, end))
    if prepared is None:
        blocks, spec_ids = joint_inputs(cands, queries, spectra, cfg["max_peaks"], model.cfg.cross_peaks if cross else 0,
                                        model.cfg.fragment_cuts, model.cfg.fragment_alternatives, mapped=mapped)
        items = blocks.uploads(max(workers, 1), device)
    else:
        blocks, spec_ids, items = prepared.blocks, prepared.spec_ids, prepared.items
    with closing(items):
        encoder = fns.spectrum if capture else None
        phase_start = begin_phase("spectrum")
        if domains is None:
            tags = ("",)
            encoded = [encode_query_spectra(model, spectra, spec_ids, cfg["max_peaks"], device, encoder=encoder)[:3]]
        else:
            tags = tuple(f"_{d or 'own'}" for d in domains)
            assert len(set(tags)) == len(tags), "each domain once"
            served = model.spec.domain_as.clone()
            encoded = []
            try:
                for d in domains:
                    model.spec.condition_domain_as(d)
                    encoded.append(encode_query_spectra(model, spectra, spec_ids, cfg["max_peaks"], device,
                                                        encoder=encoder)[:3])
            finally:
                model.spec.domain_as.copy_(served)
        end_phase("spectrum", phase_start)

        scale = model.scale().item()
        n = cands.height
        kinds = tuple(k + t for t in tags for k in (("inv", "xe", "joint") if cross else ("inv",)))
        sums = {k: torch.zeros(n, device=device) for k in kinds} if reduce else {}
        maxs = {k: torch.full((n,), -torch.inf, device=device) for k in kinds} if reduce else {}
        count = torch.zeros(n, device=device) if reduce else None
        graph_d = model.cfg.graph_d
        sink_seconds = 0.0
        n_pairs = 0
        ann = torch.from_numpy(blocks.ann).to(device) if cross else None
        key_code = torch.from_numpy(blocks.key_code).to(device) if cross and hasattr(blocks, "key_code") else None
        block = None

        def cross_chunks(lo: int, hi: int, evidence: dict) -> None:
            P, mol, ps, pa = block["pairs"], block["mol"], block["pair_spec"], block.get("pair_ann")
            for b in range(lo, hi, PAIR_CHUNK):
                idx = torch.arange(b, b + PAIR_CHUNK, device=device).clamp(max=P - 1)
                m, s, local = mol[idx], ps[idx], idx - lo
                for tag, (_, spec_q, spec_len) in zip(tags, encoded, strict=True):
                    result = fns.pairs({"qs": (spec_q, s), "x_len": (spec_len, s), "ann": (ann, pa[idx]),
                                        "kv": (block["states"], m), "kv_valid": (block["valid"], m)}
                                       | {k: (v, local) for k, v in evidence.items()})
                    if pair_sink is not None:
                        result, state = result
                        block["final_state"][b : b + PAIR_CHUNK] = state[: P - b]
                    block["xe" + tag][b : b + PAIR_CHUNK] = result[: P - b]

        for part, host, item in tqdm(items, desc="joint score parts"):
            if part.first:
                block, skip = None, False
                if pair_skip is not None:
                    pair_cand, pair_spec = pair_indices(host["cand_pairs"].numpy(), host["cand_spec_lo"].numpy())
                    skip = pair_skip({"cand": host["cand"], "pair_cand": torch.from_numpy(pair_cand),
                                      "pair_spec": torch.from_numpy(pair_spec)}, spec_ids)
                if not skip:
                    block = {k: item[k].clone() for k in ("cand", "cand_mol", "cand_pairs", "pair_ann") if k in item}
                    block["pairs"] = part.pairs
                    block["pair_cand"], block["pair_spec"] = device_pair_indices(item["cand_pairs"],
                                                                                 item["cand_spec_lo"], part.pairs)
                    if cross and "pair_ann" not in block:
                        code = block["pair_spec"] * blocks.n_formulas + item["cand_formula"][block["pair_cand"]]
                        block["pair_ann"] = torch.searchsorted(key_code, code)
                    block["mol"] = block["cand_mol"][block["pair_cand"]]
                    block["emb"] = torch.empty(part.mols, model.cfg.d_embed, device=device)
                    if cross:
                        block["states"] = torch.empty(part.mols, TOWER_TOKENS, graph_d, device=device)
                        block["valid"] = torch.empty(part.mols, TOWER_TOKENS, device=device, dtype=torch.bool)
                        block |= {"xe" + t: torch.empty(part.pairs, device=device) for t in tags}
                        if pair_sink is not None:
                            block["final_state"] = torch.empty(part.pairs, graph_d, device=device)
            if block is None:
                continue
            if part.kind == TOWER:
                phase_start = begin_phase("molecule")
                a, b, c = part.lo, part.hi, part.hi - part.lo
                e, st, va = fns.molecules(item["chunk"])
                block["emb"][a:b] = e[:c]
                if cross:
                    block["states"][a:b], block["valid"][a:b] = st[:c], va[:c]
                end_phase("molecule", phase_start)
            else:
                phase_start = begin_phase("pair")
                cross_chunks(part.lo, part.hi, {k: v for k, v in item.items() if k in ("frag", "fstat", "fmask")
                                                or k.startswith("alt_")})
                end_phase("pair", phase_start)
            if not part.last:
                continue
            phase_start = begin_phase("pair")
            if cross and part.kind == TOWER:
                if model.cfg.fragment_cuts and model.cfg.cross_peaks:
                    raise ValueError(f"block {part.block} has no fragment evidence, which the model's cross head reads")
                cross_chunks(0, part.pairs, {})
            mol, ps = block["mol"], block["pair_spec"]
            scores = {}
            for tag, (spec_emb, _, _) in zip(tags, encoded, strict=True):
                scores["inv" + tag] = scale * (block["emb"][mol] * spec_emb[ps]).sum(-1)
                if cross:
                    scores["xe" + tag] = block["xe" + tag]
                    scores["joint" + tag] = scores["inv" + tag] + scores["xe" + tag]
            n_pairs += part.pairs
            cand = block["cand"]
            end_phase("pair", phase_start)
            if pair_sink is not None:
                sink_start = time.perf_counter()
                pair_sink(cand[block["pair_cand"]], torch.as_tensor(spec_ids, device=device)[ps], scores,
                          block.get("final_state"))
                sink_seconds += time.perf_counter()-sink_start
            if reduce:
                lengths = block["cand_pairs"]
                count[cand] = lengths.to(count.dtype)
                for k, v in scores.items():
                    sums[k][cand] = torch.segment_reduce(v, "sum", lengths=lengths, unsafe=True)
                    maxs[k][cand] = torch.segment_reduce(v, "max", lengths=lengths, unsafe=True)
            block = None
    if context is not None:
        torch.cuda.synchronize(device)
        context.last_timings = {"prepare_seconds": prepared.preparation_seconds,
                                "loader_wait_seconds": blocks.waited, "sink_seconds": sink_seconds,
                                "candidate_rows": n, "spectrum_rows": len(spec_ids), "pairs": n_pairs,
                                "distinct_graphs": len(np.unique(blocks.graph_row)),
                                "total_seconds": time.perf_counter()-started,
                                "gpu_timeline_seconds": {name: sum(a.elapsed_time(b) for a, b in events)/1000
                                                         for name, events in gpu_intervals.items()}}
    if not reduce:
        return None
    out = {f"{k}_{agg}{t}": v for t in tags for k in (("inv", "xe", "joint") if cross else ("inv",))
           for agg, v in (("mean", sums[k + t] / count), ("max", maxs[k + t]))}
    return cands.select("qid", "ik14").with_columns(*(pl.Series(k, v.cpu().numpy()) for k, v in out.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--unseen-lib", default="unknown", help="library to condition spectra as (test spectra have none)")
    ap.add_argument("--own-library", action="store_true",
                    help="condition spectra of training libraries as their library (eval queries only; the test cannot)")
    ap.add_argument("--domain", choices=("", *DOMAINS), default=None,
                    help='condition spectra as this acquisition domain ("": their own; default: the model\'s serve_domain)')
    ap.add_argument("--threaded-prefetch", action="store_true",
                    help="ignored: graph batches are collated in worker processes (kept for existing command lines)")
    args = ap.parse_args()
    if args.domain is not None and args.own_library:
        ap.error("--domain conditions test spectra; --own-library keeps every spectrum's own conditioning")
    use_expandable_segments()
    use_blocking_sync()
    device = torch.device("cuda")
    model, cfg = load_inverse(args.ckpt, device, args.unseen_lib, args.own_library, args.domain)
    columns = ["qid", "ik14", "smiles"] + (["formula"] if cfg["model"].get("mol_tower") == "graph" else [])
    cands = pl.read_parquet(args.candidates, columns=columns)
    queries = read_queries(args.queries)
    out = score_candidates(model, cfg, cands, queries, SpectrumStore(args.spectra), device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
