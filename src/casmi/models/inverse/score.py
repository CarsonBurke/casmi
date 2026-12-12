"""Score candidates with a trained inverse model: scale * cosine between query-spectrum and molecule
embeddings (`inv_*`) and, for a model with a cross head, its logit for each (spectrum, candidate) pair
(`xe_*`) and their sum (`joint_*`), each as the mean and max over the query's spectra.

    uv run python -m casmi.inverse.score --ckpt runs/inverse/base/best.pt --out data/eval/scores/inv_base.parquet
"""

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

from casmi.batchbuf import layout, views
from casmi.batchring import TIMELINE, BatchRing, primed
from casmi.cuda_graph import (
    GraphedForward,
    StaticBatch,
    compile_static,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.data.domains import DOMAINS
from casmi.device import amp_dtype, cuda_autocast
from casmi.e2s import graphtable
from casmi.inverse.annotate import N_ANN, annotate_keys, formula_counts, ion_deltas
from casmi.inverse.atom_masks import ATOM_MASK_BYTES
from casmi.inverse.data import (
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
from casmi.inverse.fragments import (
    N_FRAGMENT_STATS,
    fragment_windows,
    match_alternatives,
    match_fragment_windows,
    match_fragments,
    molecule_fragments,
)
from casmi.inverse.model import TOWER_TOKENS, InverseConfig, InverseModel, fragment_atoms
from casmi.molgraph import GraphStore, graph_cache
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.structure import featurise

ROOT = Path(__file__).resolve().parents[4]


def load_inverse(ckpt: Path, device, unseen_lib: str = "unknown", own_library: bool = False,
                 domain: str | None = None) -> tuple[InverseModel, dict]:
    """The model in eval mode, conditioning every spectrum as a test spectrum, whose library is never a
    training library: as `unseen_lib` (SpectrumEncoder.condition_unseen_as). With `own_library`,
    spectra of training libraries keep their library's conditioning instead. Test spectra are conditioned as
    `domain` too (None: the model's `serve_domain`; "": their own domain)."""
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if state["config"]["model"].get("source_prior"):  # it never sees a spectrum, and test libraries are untrained rows
        raise ValueError(f"{ckpt} is a source prior: a training-time offset (`priors`), not a scorer")
    model = InverseModel(InverseConfig(**state["config"]["model"]))
    model.load_state_dict(state["model"])
    model.to(device)
    if not model.spec.redirectable:  # no library or domain conditioning to redirect: every spectrum as itself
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


# Molecules per encoder call: its first layer densifies the fingerprints, (chunk, FP_DIM) values.
MOL_CHUNK = 16384


@torch.no_grad()
def embed_rows(model, fps: FingerprintStore, rows: np.ndarray, device) -> torch.Tensor:
    """Float32 embeddings of these store rows (gathered in this order)."""
    out = []
    for a in range(0, len(rows), MOL_CHUNK):
        with cuda_autocast(device, amp_dtype(device)):
            out.append(model.mol(**fps.gather(rows[a : a + MOL_CHUNK]).to(device)).float())
    return torch.cat(out)


@torch.no_grad()
def embed_spectra(model, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device, chunk: int = 1024) -> torch.Tensor:
    """Float32 embeddings of these spectra, packed into token rows of one full spectrum (embeddings do
    not depend on the packing)."""
    row_len = -(-(1 + max_peaks) // 8) * 8
    out = []
    for a in range(0, len(ids), chunk):
        b = {k: v.to(device) for k, v in collate_spectra(spectra, ids[a : a + chunk].tolist(), max_peaks, row_len).items()}
        with cuda_autocast(device, amp_dtype(device)):
            out.append(model.spec(b).float())
    return torch.cat(out)


def cpu_grant() -> int:
    """The CPUs this process may run on (an mlq job's grant): the most worker processes or threads it starts."""
    return len(os.sched_getaffinity(0))


def score_candidates(model, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                     device, block: int = 262144, workers: int | None = None) -> pl.DataFrame:
    """Per (qid, ik14): mean and max over the query's spectra of scale * cosine similarity (`inv_*`)
    and, with a cross head, of its logits (`xe_*`); `cands` has qid, ik14 and smiles (and formula, for
    the graph tower).

    Candidates (sorted by qid) are scored in blocks of whole queries; molecule embeddings are computed
    per block and never held for the whole table (tens of millions x d_embed would not fit).
    Fingerprints come from the cross-run cache (`fp_cache`). `workers`: collation processes (default: the CPUs this
    process may run on, its job's grant, at most MAX_WORKERS).
    """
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
        # Each distinct molecule once, read in cache order: the cache is a multi-GB memory map, and
        # gathering it in candidate order is random access (page faults without readahead).
        uniq, inv = np.unique(cand_mol[a:b], return_inverse=True)
        emb = embed_rows(model, fps, uniq, device)[torch.from_numpy(inv).to(device)]
        for qid, lo, hi in pending:
            sc = scale * emb[lo - a : hi - a] @ spec_emb[spec_rows[qid]].T  # (n_cands, n_spectra)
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


# Graph-tower scoring: molecules per tower call and their token rows (static shapes, compiled once),
# (spectrum, candidate) pairs per cross-head call, and candidates per block (the tower states of its
# distinct molecules, (TOWER_TOKENS, graph_d) each, stay on the GPU while the block's pairs are scored).
MOL_CHUNK = 4096
GRAPH_ROWS = 1024
GRAPH_ROW_LEN = 136
MOL_ENTRIES = MOL_CHUNK * 320
PAIR_CHUNK = 4096
BLOCK_CANDS = 16384
# Cross-head chunks per collated pair part: ~15 MB of fragment evidence at 64 cross peaks, about a tower batch's
# 11 MiB, so parts are of one size and a block is collated by many workers at once.
PART_PAIR_CHUNKS = 2
# Blocks planned (and collated by one ring) at a time: a table is planned window by window, the next while the
# current one is scored, so the plans held stay bounded (~40 B per candidate of the window) and a block's cache rows
# are read for its plan shortly before its parts read them again, not a whole table earlier.
WINDOW_BLOCKS = 16
# A table's fill pieces (`graphtable.csr_window`'s `piece`): a window's records are 2-30 MB a block, so graphtable's
# 32 MiB pieces would leave a small window's fill on one thread.
TABLE_PIECE = 4 << 20
# Collation workers by default: outside an mlq job the grant is the whole host, and each worker holds two pinned
# ring slots of up to ~16 MB.
MAX_WORKERS = 16


TOWER_SHAPE = InverseShape(spectra=1, rows=1, row_len=8, peaks=1, mols=MOL_CHUNK + 1, entries=MOL_ENTRIES, ce_values=1,
                           graph_rows=GRAPH_ROWS, graph_row_len=GRAPH_ROW_LEN)


def chunk_plan(shape: InverseShape, tokens: np.ndarray, entries: np.ndarray) -> np.ndarray:
    """Boundaries (k + 1,) of the tower batches molecules with these graph token and fingerprint entry counts take, in
    order: greedily as many as fit the shape's molecule slots, fingerprint entries and (first-fit decreasing) token
    rows."""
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
    """One tower batch of molecules that fit it (one span of `chunk_plan`), collated into `out` if given."""
    buf, dropped = shape.collate(None, [], MolBatch(fps.gather(fp_rows), np.arange(len(fp_rows)), None, graphs, graph_rows),
                                 out=out)
    assert dropped == 0
    return buf


def molecule_chunks(shape: InverseShape, fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray,
                    graph_rows: np.ndarray) -> list[tuple[torch.Tensor, int]]:
    """Collated tower batches of these molecules (`chunk_plan`), in order, with their molecule counts."""
    bounds = chunk_plan(shape, graphs.atoms(graph_rows) + 1, fps.lengths(fp_rows))
    return [(collate_chunk(shape, fps, graphs, fp_rows[a:b], graph_rows[a:b]), b - a) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


TOWER, PAIRS = 0, 1


class Part(NamedTuple):
    """One collated part of a block (`JointBlocks`): a tower batch of its molecules lo:hi (`TOWER`), or the fragment
    evidence of its pairs lo:hi (`PAIRS`). The block's first part (a tower batch) also carries the block's fields:
    its candidates (`cand`), each one's molecule (`cand_mol`, of the block's `mols` distinct ones) and pair count
    (`cand_pairs`). Its `pairs` pairs' candidates, spectra and annotations (`pair_cand`, `pair_spec`,
    `pair_ann`) as per-candidate fields to rebuild them from (`pair_indices`): each candidate's first spectrum
    (`cand_spec_lo`) and, with a cross head, formula (`cand_formula`; a store of whole blocks, `block_parts`, gives
    `pair_ann` itself)."""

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
    """A block's pairs lo:hi (default: all), candidate by candidate (each candidate's spectra in order): each pair's
    candidate (a row of the block) and spectrum, from each candidate's pair count and first spectrum."""
    ends = np.cumsum(cand_pairs)
    k = np.arange(lo, int(ends[-1]) if hi is None else hi)
    pair_cand = np.searchsorted(ends, k, side="right")
    return pair_cand, cand_spec_lo[pair_cand] + k - (ends - cand_pairs)[pair_cand]


def device_pair_indices(cand_pairs: torch.Tensor, cand_spec_lo: torch.Tensor,
                        pairs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`pair_indices` of a whole block on its device (no host sync: `pairs` is its pair count)."""
    rows = torch.arange(len(cand_pairs), device=cand_pairs.device)
    pair_cand = torch.repeat_interleave(rows, cand_pairs, output_size=pairs)
    starts = torch.cumsum(cand_pairs, 0) - cand_pairs
    k = torch.arange(pairs, device=cand_pairs.device)
    return pair_cand, cand_spec_lo[pair_cand] + k - starts[pair_cand]


@dataclass(frozen=True)
class MoleculeTable:
    """A window's molecule records read once into memory, in place of the memory-mapped caches: `fps` and `graphs`
    are stores over the window's distinct fingerprint and graph rows (`fp_rows`, `graph_rows`, ascending: cache
    rows), row i of each the cache's row `fp_rows[i]` / `graph_rows[i]` byte for byte, so the packing code reads them
    as it reads the caches, at the window's rows (`at`). Read by `casmi.e2s.graphtable.csr_window`: each column's
    records in ascending row order, asked of the kernel a few pieces ahead of a copy on a few threads, where packing
    from the maps faults them in a page at a time, and the graph records twice (tower batch, then fragment
    evidence). Its arrays are read-only: forked collators share them."""

    fps: FingerprintStore
    graphs: GraphStore
    fp_rows: np.ndarray
    graph_rows: np.ndarray

    @staticmethod
    def columns(fps: FingerprintStore, graphs: GraphStore) -> tuple[dict, dict]:
        """The stores' record columns as `csr_window` takes them: (fingerprints', graphs')."""
        fp = {"idx": (fps.idx, fps.off)} | ({} if fps.val is None else {"val": (fps.val, fps.off)})
        return fp, {"data": (graphs.data, graphs.off)}

    @classmethod
    def nbytes(cls, fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray, graph_rows: np.ndarray) -> int:
        """The bytes `read` holds for these molecules, from the stores' offsets alone (`graphtable.csr_bytes`, less
        the copy of the fingerprints' offsets the fill also returns for `val`)."""
        fp, graph = cls.columns(fps, graphs)
        fp_rows, graph_rows = np.unique(fp_rows), np.unique(graph_rows)
        shared = 8 * (len(fp_rows) + 1) * (len(fp) - 1)
        return graphtable.csr_bytes(fp, fp_rows) - shared + graphtable.csr_bytes(graph, graph_rows)

    @classmethod
    def read(cls, fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray, graph_rows: np.ndarray,
             threads: int = graphtable.THREADS) -> MoleculeTable:
        """The table of these molecules (cache rows, any order, repeats allowed), filled on `threads` threads. The
        maps' pages the fill touched are unmapped from this process after it, and the maps' advice (random during the
        fill) is the default again (`_released`)."""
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
        """These molecules' rows in the table's stores (each a row the table holds)."""
        return np.searchsorted(self.fp_rows, fp_rows), np.searchsorted(self.graph_rows, graph_rows)


def _released(maps: list[np.ndarray]) -> None:
    """These read-only maps' pages unmapped from this process (`madvise(MADV_DONTNEED)`: they stay in the page cache,
    no longer counted as this process's) and their advice back to the default, after a table's fill advised them
    random (`casmi.cache.random_access`). Their maps alone: `casmi.cache.release_random` is process-wide. A map shared
    with another table's fill on another thread costs that fill page faults at most, never a wrong byte."""
    for x in maps:
        mapped = getattr(x, "_mmap", None)
        if isinstance(x, np.memmap) and mapped is not None and x.mode == "r" and not mapped.closed:
            mapped.madvise(mmap.MADV_DONTNEED)
            mapped.madvise(mmap.MADV_NORMAL)


@dataclass
class BlockPlan:
    """A block's candidates (rows of `cands`, in cache order), its distinct molecules (graph-cache rows `uniq`, their
    fingerprint rows `fp_rows`), each candidate's molecule (`cand_mol`, into `uniq`) and spectrum count (`n_spec`),
    and the tower batches of `uniq` (`chunk_plan` boundaries). The molecules' records are read from `fps` and `graphs`
    at rows `fp_at` and `graph_at`: its window's `MoleculeTable`, or the caches themselves at the cache rows."""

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
    """Candidates in blocks of BLOCK_CANDS rows, taken in graph-cache order (`order`): the caches are
    tens of GB, and a block of whole queries would read its molecules from all over them (a page
    fault each), while a cache-ordered block reads a contiguous stretch and meets each structure
    shared by several queries once. A block holds its candidates (`cand`, rows of `cands`), its
    distinct molecules as collated tower batches and its (spectrum, candidate) pairs, candidate by
    candidate. Candidate i's spectra are rows spec_lo[i] .. spec_hi[i] - 1 of `spec_mz`, `spec_deltas`
    and `spec_prec` (their cross peaks' m/z, ion deltas and precursor m/z).

    With a cross head (`cross_peaks`), each pair has the annotation of its spectrum's cross peaks
    against the candidate's formula: one per distinct (spectrum, formula), all computed up front into
    `ann` (keys, 1 + cross_peaks, N_ANN), which pairs index (`pair_ann`). With `fragment_cuts`, each
    pair also has its fragment evidence (`casmi.inverse.fragments`, as `InverseShape.collate` gives it
    in training).

    Scoring collates blocks in parts (`Part`, `parts`): each tower batch, then each range of PART_PAIR_CHUNKS
    cross-head chunks of the block's pairs, so the heaviest block (the large molecules at one end of the cache: 24 s
    on one core, of the np500 gate's first 100 queries) is collated by many workers at once. Every block is planned
    up front (`plan`), so every part's flat layout (`casmi.batchbuf`) and size are known before any is collated,
    and forked workers write the parts in place into page-locked ring slots (`uploads`). `self[i]` is block i
    collated whole, here.

    A window's parts read its molecules' records from one `MoleculeTable`, filled as the window is planned (with
    `table`, opt-in: set `JointBlocks.table = True`; without it, the parts fault them in from the caches). `tables`: each
    window's table rows (fingerprint, graph), bytes and fill seconds, in the order planned."""

    table = False  # opt-in until a paired read clears the merge rule (record: 2026-11-23_inverse2_score-window-table)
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
        # Each spectrum's query m/z: the precursor, then the cross peaks.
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
        """A CPU-prepared annotation plan. The tape provides the fragment evidence for every pair part."""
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
        # Planned so far: each window's parts (`planned`, indices into `parts`), every part's layout and size, and the
        # plans of the blocks whose ring has not forked yet (`plans`: a window's go once its ring's workers hold them).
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
        """Whether pairs carry fragment evidence (collated in `PAIRS` parts): with fragment cuts and a cross head."""
        return bool(self.fragment_cuts and self.cross_peaks)

    def plan(self, window: int, threads: int = 1) -> range:
        """Window `window`'s blocks' distinct molecules and tower batches (`BlockPlan`), on `threads` threads (they
        wait on reads of the caches), and so their parts (appended to `parts`) and layouts; once. Returns the parts'
        indices. The first plan then runs each compiled function a part's collation calls on one molecule and one
        pair, so forked workers inherit them compiled and loaded."""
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
        """Window `window`'s `MoleculeTable`: every molecule of its blocks, on up to `threads` threads."""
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
        # Distinct molecules in cache order (ascending reads of the caches, or of the window's table).
        uniq, first, cand_mol = np.unique(self.graph_row[cand], return_index=True, return_inverse=True)
        fp_rows = self.fp_row[cand][first]
        fps, graphs, (fp_at, graph_at) = ((self.fps, self.graphs, (fp_rows, uniq)) if table is None
                                          else (table.fps, table.graphs, table.at(fp_rows, uniq)))
        bounds = chunk_plan(self.shape, graphs.atoms(graph_at) + 1, fps.lengths(fp_at))
        return BlockPlan(cand, uniq, fp_rows, cand_mol.reshape(-1).astype(np.int64),
                         self.spec_hi[cand] - self.spec_lo[cand], bounds, fps, graphs, fp_at, graph_at)

    def _parts(self, i: int, p: BlockPlan) -> list[Part]:
        """Block i's parts: its tower batches, then (with evidence) its pairs in ranges of PART_PAIR_CHUNKS chunks."""
        P, n_mols, k = int(p.n_spec.sum()), len(p.uniq), len(p.bounds) - 1
        per = PART_PAIR_CHUNKS * PAIR_CHUNK
        ranges = [(a, min(a + per, P)) for a in range(0, P, per)] if self.evidence else []
        return ([Part(i, TOWER, int(p.bounds[r]), int(p.bounds[r + 1]), r == 0, r == k - 1 and not ranges, n_mols, P)
                 for r in range(k)]
                + [Part(i, PAIRS, a, b, False, r == len(ranges) - 1, n_mols, P) for r, (a, b) in enumerate(ranges)])

    def _pairs(self, p: BlockPlan, lo: int = 0, hi: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The block's pairs lo:hi (`pair_indices`): each one's candidate (into `cand`) and spectrum."""
        return pair_indices(p.n_spec, self.spec_lo[p.cand], lo, hi)

    def pair_ann(self, cand: np.ndarray, pair_cand: np.ndarray, pair_spec: np.ndarray) -> np.ndarray:
        """Each pair's annotation row (of `ann`): its spectrum's against its candidate's formula."""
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
        """The part's flat fields (`casmi.batchbuf.layout`)."""
        if part.kind == PAIRS:
            return self._evidence_fields(part.hi - part.lo)
        out = {"chunk": (np.uint8, (TOWER_SHAPE.layout()[1],))}
        if part.first:  # per candidate, not per pair: a part's size is bounded by the block's candidates
            n = len(p.cand)
            out |= {"cand": (np.int64, (n,)), "cand_mol": (np.int64, (n,)), "cand_pairs": (np.int64, (n,)),
                    "cand_spec_lo": (np.int64, (n,))}
            if self.cross_peaks:
                out["cand_formula"] = (np.int64, (n,))
        return out

    def fill(self, j: int, buf: np.ndarray) -> None:
        """Part j collated into `buf` (zeroed, its layout's bytes: a ring slot)."""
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
        """Fragment evidence of these pairs (their molecules into `p.uniq`) into the zeroed views `v`
        (`_evidence_fields`), from the fragments of their own molecules (each molecule's are its own alone)."""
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
            v["alt_query"][:] = -1  # no explanation (`alternative_buffers`)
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
        """Part j's fields: views of its flat buffer `buf` (host or device)."""
        return views(buf, self.layouts[j][0])

    def _collate(self, part: Part, p: BlockPlan) -> dict[str, torch.Tensor]:
        """A part collated here, in a buffer of its own."""
        lay, nbytes = layout(self._fields(part, p))
        buf = np.zeros(nbytes, np.uint8)
        self._fill(part, p, views(buf, lay))
        return views(torch.from_numpy(buf), lay)

    def __getitem__(self, i: int) -> dict:
        """Block i collated whole, here (planned alone): `index`, `cand`, `cand_mol`, `pair_cand`, `pair_spec` (and
        `pair_ann`), `chunks` (collated tower batches with their molecule counts) and the evidence (`frag`, `fmask`,
        `fstat`; `alternatives`: query, code, mask, error)."""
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
        else:  # no cross head: the precursor's evidence alone, which scoring never collates
            lay, nbytes = layout(self._evidence_fields(len(item["pair_cand"])))
            fields = views(torch.zeros(nbytes, dtype=torch.uint8), lay)
            self._evidence(p, p.cand_mol[pair_cand], pair_spec, {k: t.numpy() for k, t in fields.items()})
        item |= {k: fields[k] for k in ("frag", "fmask", "fstat")}
        if self.fragment_alternatives:
            item["alternatives"] = {k[4:]: t for k, t in fields.items() if k.startswith("alt_")}
        return item

    def uploads(self, workers: int, device: torch.device) -> Iterator[tuple[Part, dict, dict]]:
        """(part, host fields, device fields) of every part, in order: window by window (`WINDOW_BLOCKS`), collated by
        up to `workers` forked processes (no more than the window's parts or the CPUs this process may run on) into
        page-locked ring slots and copied in on a copy stream (`casmi.batchring.BatchRing.uploads`, whose lifetimes
        the fields have). The first window is planned and its ring started now, so the workers collate while the
        caller does other work; each next window is planned on a thread while the current one is scored, and its
        ring starts once the current window's last block begins, so its first parts are ready when that block ends.
        Closing it stops them. `waited`: the seconds its consumer waited for parts; `timeline`: each part's, in
        order (`BatchRing.timeline`), for the parts its rings reached."""
        return primed(self._uploads(max(1, workers), torch.device(device)))

    def _ring(self, window: int, workers: int, device: torch.device):
        parts = self.plan(window, workers)
        sizes = np.array([self.layouts[j][1] for j in parts], np.int64)
        ring = BatchRing(sizes, lambda j, buf, lo=parts.start: self.fill(lo + j, buf),
                         max(1, min(workers, len(parts), cpu_grant())), device)
        items = ring.uploads()  # its workers forked, each with its own copy of the window's plans
        # Only the ring's workers read them (and its table). Held here too, they would be inherited by the next
        # window's ring as it forks and live as long as it does: three tables resident where two are needed.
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
                        # The next ring starts once this window's last block begins, if its plan (and table) is
                        # ready by then, else when this window ends: a fill slower than the window's scoring delays
                        # the next window, never this one's remaining parts.
                        if ahead is not None and part.block == window[-1] and ahead.done():
                            ahead.result()  # planned: no thread runs while the next ring forks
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
            self.plans.clear()  # a window planned ahead and never forked


def block_parts(blocks, device) -> Iterator[tuple[Part, dict, dict]]:
    """The parts (`JointBlocks.uploads`) of blocks collated whole (`blocks[i]`, as `JointBlocks.__getitem__` gives
    them; a store of collated blocks), each field copied to `device`. The first part carries the block's `pair_ann`
    in place of `cand_formula`: a store need not keep the annotation keys to rebuild it."""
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
    items: Iterator  # its parts' started uploads (`JointBlocks.uploads`)
    preparation_seconds: float
    consumed: bool = False


class JointScoringContext:
    """One cache mapping for a bounded stream of chunks.

    At most two prepared chunks may be live: the current chunk and one lookahead, whose parts start
    collating (`JointBlocks.uploads`) when it is prepared. Collation workers are forked: they inherit
    the cache mappings and the chunk's arrays, and nothing is pickled. GPU states remain bounded by
    BLOCK_CANDS and retain Float32 precision.
    """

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
        # Full-population unique counts belong to the separately timed cache prep.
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
        """Stops every prepared chunk's collation."""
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
        # A lookahead's ring runs beside the current chunk's: each takes half the grant, so the two never exceed it.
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
    """Static tensors of these dtypes and shapes (`specs`) as one flat buffer (`casmi.cuda_graph.Shape`): a captured
    call's inputs that are not an `InverseShape` batch."""

    def __init__(self, specs: dict[str, tuple[torch.dtype, tuple[int, ...]]]):
        self.specs = specs
        self.lay, self.nbytes = layout({k: (np.uint8, (math.prod(s) * d.itemsize,)) for k, (d, s) in specs.items()})

    def layout(self) -> tuple[dict, int]:
        return self.lay, self.nbytes

    def views(self, buf: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = views(buf, self.lay)
        return {k: raw[k].view(d).view(s) for k, (d, s) in self.specs.items()}


class _Body(torch.nn.Module):
    """A scoring call's tensor body over the model (`body`: one dict of tensors in), compiled once per instance
    (`casmi.cuda_graph.compile_static`'s `_static_forward` protocol: its inputs come from scoring's own collation, so
    there is no host check to admit them). Its mode is the scored model's own: a captured forward's eval toggle
    (`GraphedForward`) sets this module's flag alone, so scoring leaves the model in the mode it found it
    (`load_inverse`: eval)."""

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
    """The cross head's logits (and with `return_state` its final states) of a pair batch: the gathered query states
    `qs`, query counts `x_len`, annotations `ann`, tower states `kv` and their validity `kv_valid`, and the fragment
    evidence (`frag`, `fstat`, `fmask`; alternatives as `alt_*`) when the model has it."""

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
    """Scoring's compiled calls for one model, autocast dtype and pair output (`return_state`).

    `molecules(buf)`: (float32 embeddings, states, validity) of a collated tower batch (`TOWER_SHAPE`'s flat buffer).
    `pairs(sources)`: the cross head (`PairBody`) on the pair batch whose input k is table[index], for each k:
    (table, index). `spectrum(packed)`: (embeddings, token states) of `pack_spectra`'s arrays. With `capture` each
    is a CUDA graph over a static batch (`casmi.cuda_graph.GraphedForward`), captured on its second call and
    replayed after; the three share one memory pool (they never replay concurrently), and the pair inputs are
    gathered straight into the graph's (no copy in). A captured call's outputs are static tensors of the shared
    pool: valid until any of the three graphs replays, so a caller copies what it keeps before the next call."""

    def __init__(self, model: InverseModel, dtype: torch.dtype, return_state: bool, capture: bool):
        self.model, self.dtype, self.capture = model, dtype, capture
        self.bodies = {"molecules": TowerBody(model, dtype)}
        if model.cross is not None:
            self.bodies["pairs"] = PairBody(model, dtype, return_state)
        if capture:
            self.bodies["spectrum"] = SpectrumBody(model, dtype)
        # Each body sees one static shape (TOWER_SHAPE, PAIR_CHUNK pairs, `encode_query_spectra`'s chunk), and its
        # graph's warm-up and capture may differ in grad mode: two specialisations each.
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
        host = torch.empty(shape.nbytes, dtype=torch.uint8)  # pageable: the copy in has read it once it returns
        for k, v in shape.views(host).items():
            v.copy_(tensors[k])
        return self._graph("spectrum", shape, specs)(host)


def joint_functions(model: InverseModel, dtype, return_state: bool, capture: bool) -> JointFunctions:
    """The model's `JointFunctions`, made once per (dtype, return_state, capture) and reused across calls."""
    cache = model.__dict__.setdefault("_joint_functions", {})
    key = (dtype, return_state, capture)
    if key not in cache:
        cache[key] = JointFunctions(model, dtype, return_state, capture)
    return cache[key]


@torch.no_grad()
def encode_query_spectra(model: InverseModel, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device,
                         chunk: int = 1024, encoder=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray]]:
    """Per spectrum: float32 embedding, the encoder states of its cross queries (condition token, then
    `cross_top` peaks; padded with the condition token), their count and the queried peaks' m/z. `encoder`: a
    captured encoder of `pack_spectra`'s arrays (`JointFunctions.spectrum`), on chunks padded to `chunk` spectra
    (one static shape); None: the eager encoder."""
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
    """Plan inputs in native acquisition and candidate order for scoring or offline pair preparation."""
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
    """`score_candidates` for the graph tower: block by block (`JointBlocks`), the block's distinct molecules embedded
    and every (spectrum, candidate) pair of it scored by the retrieval score and the cross head. `mapped` can supply
    the candidate-order fingerprint and graph cache rows and their stores, as in `JointBlocks`. Blocks are collated
    in parts by `workers` forked processes (at least one), each part uploaded beside the previous one's kernels
    (`JointBlocks.uploads`); a prepared chunk brings its own (`prepared.items`, as `JointBlocks.uploads` or
    `block_parts` yields them).

    With `domains`, every pair is scored once per acquisition domain the spectra are conditioned as ("": each
    spectrum's own; `SpectrumEncoder.condition_domain_as`), sharing the domain-free work (collation and the molecule
    tower); the columns are suffixed by the domain ("own" for ""), and the model's conditioning is restored after.

    Optional pair_sink receives individual evidence before reductions, a block at a time. Extraction resumes can use
    pair_skip(item, spec_ids) to skip completed blocks (`item`: the block's `cand`, `pair_cand` and `pair_spec`, on
    the host); returned reductions then cover only processed pairs and must not be used as full candidate scores.
    A candidate's pairs all lie in one block, so its mean and max are reduced there in a fixed order: the columns are
    repeatable bit for bit.
    """
    if pair_skip is not None and pair_sink is None:
        raise ValueError("block skipping is only valid for a resumable evidence sink")
    if domains is not None and (pair_sink is not None or not reduce or not domains):
        raise ValueError("domain-conditioned scoring reduces to columns; it has no pair sink")
    device = torch.device(device)
    cross = model.cross is not None
    capture = capture and device.type == "cuda"  # CUDA graphs: on the CPU the compiled calls run as they are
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
        items = blocks.uploads(max(workers, 1), device)  # collating while the spectra are encoded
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
        # The annotation keys, to find each pair's annotation row (`JointBlocks.pair_ann`) where a part has no rows.
        key_code = torch.from_numpy(blocks.key_code).to(device) if cross and hasattr(blocks, "key_code") else None
        block = None  # the current block's state on the device, from its first part to its last

        def cross_chunks(lo: int, hi: int, evidence: dict) -> None:
            """The cross head on the block's pairs lo:hi, in chunks of PAIR_CHUNK from lo (the block's last chunk
            padded with its last pair), with these pairs' fragment fields (`evidence`, rows from lo)."""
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
                    # The part's buffers are reused two parts on: the block keeps its own copies (or derivations).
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
            if cross and part.kind == TOWER:  # no fragment evidence: the cross head runs on the whole block here
                if model.cfg.fragment_cuts and model.cfg.cross_peaks:  # a store of blocks without the evidence the model reads
                    raise ValueError(f"block {part.block} has no fragment evidence, which the model's cross head reads")
                cross_chunks(0, part.pairs, {})
            mol, ps = block["mol"], block["pair_spec"]
            scores = {}
            for tag, (spec_emb, _, _) in zip(tags, encoded, strict=True):
                scores["inv" + tag] = scale * (block["emb"][mol] * spec_emb[ps]).sum(-1)
                if cross:
                    scores["xe" + tag] = block["xe" + tag]
                    # the sum the training validation selects by (val_sum_mrr)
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
