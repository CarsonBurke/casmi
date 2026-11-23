"""Score candidates with a trained inverse model: scale * cosine between query-spectrum and molecule
embeddings (`inv_*`) and, for a model with a cross head, its logit for each (spectrum, candidate) pair
(`xe_*`) and their sum (`joint_*`), each as the mean and max over the query's spectra.

    uv run python -m casmi.inverse.score --ckpt runs/inverse/base/best.pt --out data/eval/scores/inv_base.parquet
"""

from __future__ import annotations

import argparse
import copy
import multiprocessing as mp
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from casmi.data.domains import DOMAINS
from casmi.device import amp_dtype
from casmi.inverse.annotate import N_ANN, annotate_keys, formula_counts, ion_deltas
from casmi.inverse.atom_masks import pack_atom_masks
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
    alternatives,
    fragment_windows,
    match_fragment_windows,
    match_fragments,
    molecule_fragments,
)
from casmi.inverse.model import TOWER_TOKENS, InverseConfig, InverseModel, fragment_atoms
from casmi.molgraph import GraphStore, graph_cache
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.structure import featurise

ROOT = Path(__file__).resolve().parents[3]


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
        with torch.autocast("cuda", dtype=amp_dtype()):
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
        with torch.autocast("cuda", dtype=amp_dtype()):
            out.append(model.spec(b).float())
    return torch.cat(out)


def score_candidates(model, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                     device, block: int = 262144, workers: int = 16, *, threaded_prefetch: bool = False) -> pl.DataFrame:
    """Per (qid, ik14): mean and max over the query's spectra of scale * cosine similarity (`inv_*`)
    and, with a cross head, of its logits (`xe_*`); `cands` has qid, ik14 and smiles (and formula, for
    the graph tower).

    Candidates (sorted by qid) are scored in blocks of whole queries; molecule embeddings are computed
    per block and never held for the whole table (tens of millions x d_embed would not fit).
    Fingerprints come from the cross-run cache (`fp_cache`).
    """
    assert cands["qid"].is_sorted(), "candidates must be sorted by qid"
    if model.cfg.mol_tower == "graph":
        return score_joint(model, cfg, cands, queries, spectra, device, workers, threaded_prefetch=threaded_prefetch)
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


class JointBlocks(Dataset):
    """Candidates in blocks of BLOCK_CANDS rows, taken in graph-cache order (`order`): the caches are
    tens of GB, and a block of whole queries would read its molecules from all over them (a page
    fault each), while a cache-ordered block reads a contiguous stretch and meets each structure
    shared by several queries once. An item holds a block's candidates (`cand`, rows of `cands`), its
    distinct molecules as collated tower batches and its (spectrum, candidate) pairs, candidate by
    candidate. Candidate i's spectra are rows spec_lo[i] .. spec_hi[i] - 1 of `spec_mz`, `spec_deltas`
    and `spec_prec` (their cross peaks' m/z, ion deltas and precursor m/z).

    With a cross head (`cross_peaks`), each pair has the annotation of its spectrum's cross peaks
    against the candidate's formula: one per distinct (spectrum, formula), all computed up front into
    `ann` (keys, 1 + cross_peaks, N_ANN), which pairs index (`pair_ann`). With `fragment_cuts`, each
    pair also has its fragment evidence (`casmi.inverse.fragments`, as `InverseShape.collate` gives it
    in training)."""

    def __init__(self, cands: pl.DataFrame, spec_lo: np.ndarray, spec_hi: np.ndarray, spec_mz: list[np.ndarray],
                 spec_deltas: np.ndarray, spec_prec: np.ndarray, cross_peaks: int, fragment_cuts: int = 0,
                 fragment_alternatives: int = 0, *, mapped=None, prepare_windows: bool = True):
        if mapped is None:
            fp_c, g_c = fp_cache(), graph_cache()
            rows = featurise.ensure(cands["smiles"], {"drawn": g_c.drawn, "fp": fp_c, "molgraph": g_c}, workers=20)
            self.fp_row, self.graph_row = rows["fp"], rows["molgraph"]
            self.fps, self.graphs = FingerprintStore.cached(fp_c), GraphStore.cached(g_c)
        else:
            self.fp_row, self.graph_row, self.fps, self.graphs = mapped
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
        self.shape = TOWER_SHAPE
        self.blocks = [(a, min(a + BLOCK_CANDS, cands.height)) for a in range(0, cands.height, BLOCK_CANDS)]

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, i: int) -> dict:
        lo, hi = self.blocks[i]
        cand = self.order[lo:hi]
        # Distinct molecules in cache order (sequential reads of the memory-mapped caches).
        uniq, first, cand_mol = np.unique(self.graph_row[cand], return_index=True, return_inverse=True)
        chunks = molecule_chunks(self.shape, self.fps, self.graphs, self.fp_row[cand][first], uniq)
        n_spec = self.spec_hi[cand] - self.spec_lo[cand]
        pair_cand = np.repeat(np.arange(len(cand)), n_spec)
        pair_spec = self.spec_lo[cand][pair_cand] + np.arange(len(pair_cand)) - np.repeat(np.cumsum(n_spec) - n_spec, n_spec)
        item = {"index": i, "cand": torch.from_numpy(cand), "chunks": chunks, "cand_mol": torch.from_numpy(cand_mol),
                "pair_cand": torch.from_numpy(pair_cand), "pair_spec": torch.from_numpy(pair_spec)}
        if self.cross_peaks:
            code = pair_spec * self.n_formulas + self.formula_id[cand][pair_cand]
            item["pair_ann"] = torch.from_numpy(np.searchsorted(self.key_code, code))
        if self.fragment_cuts:
            frags = molecule_fragments(*self.graphs.gather(uniq), self.fragment_cuts)
            code = np.zeros((len(pair_cand), 1 + self.cross_peaks), np.uint8)
            mask = np.zeros((len(pair_cand), 1 + self.cross_peaks, 2), np.uint64)
            stat = np.zeros((len(pair_cand), 1 + self.cross_peaks, N_FRAGMENT_STATS), np.float32)
            if self.match_windows is None:
                match_fragments(*frags, cand_mol[pair_cand], pair_spec, self.query_mz, self.query_n, self.spec_deltas,
                                code, mask, stat)
            else:
                match_fragment_windows(*frags, cand_mol[pair_cand], pair_spec, self.query_n, *self.match_windows,
                                       code, mask, stat)
            item |= {"frag": torch.from_numpy(code), "fmask": torch.from_numpy(mask.view(np.int64)),
                     "fstat": torch.from_numpy(stat)}
            if self.fragment_alternatives:
                alt = alternatives(frags, cand_mol[pair_cand], pair_spec, self.query_mz, self.query_n,
                                   self.spec_deltas, self.fragment_alternatives)
                alt["mask"] = pack_atom_masks(alt["mask"])
                item["alternatives"] = {k: torch.from_numpy(v) for k, v in alt.items()}
        return item


_WORKER_STORES = None


def block_items(blocks: JointBlocks, workers: int, *, threaded: bool):
    """Collate independent host blocks ahead of scoring and hand them off in cache order."""
    if workers < 0:
        raise ValueError("inverse collation workers must be nonnegative")
    if not threaded:
        yield from DataLoader(blocks, batch_size=None, num_workers=workers, prefetch_factor=2 if workers else None)
        return
    if workers == 0 or len(blocks) < 2:
        yield from (blocks[i] for i in range(len(blocks)))
        return

    workers = min(workers, len(blocks), 8)
    indices = iter(range(len(blocks)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(blocks.__getitem__, i) for i in islice(indices, workers))
        try:
            while pending:
                item = pending.popleft().result()
                if (index := next(indices, None)) is not None:
                    pending.append(pool.submit(blocks.__getitem__, index))
                yield item
        finally:
            for future in pending:
                future.cancel()


def _joint_worker_init(fp_c, g_c):
    global _WORKER_STORES
    _WORKER_STORES = FingerprintStore.cached(fp_c), GraphStore.cached(g_c)


def _joint_worker_item(plan, index):
    blocks = object.__new__(JointBlocks)
    blocks.__dict__.update(plan)
    blocks.fps, blocks.graphs = _WORKER_STORES
    started, cpu_started = time.perf_counter(), time.process_time()
    item = blocks[index]
    item["collation_seconds"] = time.perf_counter()-started
    item["collation_cpu_seconds"] = time.process_time()-cpu_started
    return item


@dataclass
class PreparedJointChunk:
    owner: object
    cands: pl.DataFrame
    queries: pl.DataFrame
    blocks: JointBlocks
    spec_ids: np.ndarray
    items: list
    preparation_seconds: float
    consumed: bool = False


class JointScoringContext:
    """One cache mapping and CPU worker pool for a bounded stream of chunks.

    At most two prepared chunks may be live: the current chunk and one lookahead.
    Workers reopen immutable cache mappings once; task payloads never pickle cache
    arrays. GPU states remain bounded by BLOCK_CANDS and retain Float32 precision.
    """

    def __init__(self, model, cfg, cands, spectra, device, workers=2, capture=True, *, mapped_rows=None, max_candidates=16384, max_spectra=2048):
        started = time.perf_counter()
        self.model, self.cfg, self.cands = model, copy.deepcopy(cfg), cands
        self.dtype = amp_dtype()
        self.max_candidates, self.max_spectra = max_candidates, max_spectra
        self.spectra, self.device, self.capture = spectra, device, capture
        fp_c, g_c = fp_cache(), graph_cache()
        if mapped_rows is None:
            rows = featurise.ensure(cands["smiles"], {"drawn": g_c.drawn, "fp": fp_c, "molgraph": g_c}, workers=20)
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
        self.pool = (ProcessPoolExecutor(max_workers=min(workers, 2), mp_context=mp.get_context("forkserver"),
                                         initializer=_joint_worker_init, initargs=(fp_c, g_c)) if workers else None)
        self.pending = []
        self.closed = False
        self.buffers = {}
        self.last_timings = {}
        self.setup_seconds = time.perf_counter() - started

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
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
                             mapped=(self.fp_rows[rows], self.graph_rows[rows], self.fps, self.graphs),
                             prepare_windows=self.pool is None)
        plan = {k: v for k, v in blocks.__dict__.items() if k not in ("fps", "graphs", "ann")}
        items = ([self.pool.submit(_joint_worker_item, plan, i) for i in range(len(blocks))]
                 if self.pool is not None else [])
        prepared = PreparedJointChunk(self, cands, queries, blocks, ids, items, time.perf_counter()-started)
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

    def buffer(self, name, shape, dtype=torch.float32):
        buf = self.buffers.get(name)
        if buf is None or buf.shape[0] < shape[0]:
            buf = self.buffers[name] = torch.empty(shape, device=self.device, dtype=dtype)
        return buf[:shape[0]]


@torch.no_grad()
def encode_query_spectra(model: InverseModel, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device,
                         chunk: int = 1024, encoder=None, context=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray]]:
    """Per spectrum: float32 embedding, the encoder states of its cross queries (condition token, then
    `cross_top` peaks; padded with the condition token), their count and the queried peaks' m/z."""
    Q = model.cfg.cross_peaks if model.cross is not None else 0
    row_len = -(-(1 + max_peaks) // 8) * 8
    embs, states, lens, mzs = [], [], [], []
    for a in range(0, len(ids), chunk):
        part = ids[a : a + chunk].tolist()
        if encoder is None:
            b = {k: v.to(device) for k, v in collate_spectra(spectra, part, max_peaks, row_len).items()}
        else:
            padded = part + [part[-1]] * (chunk - len(part))
            packed = pack_spectra(spectra, padded, max_peaks, row_len, rows=chunk)
            b = {}
            for k, value in packed.items():
                tensor = torch.from_numpy(value)
                if context is None:
                    b[k] = tensor.to(device)
                else:
                    b[k] = context.buffer("spectrum_"+k, tensor.shape, tensor.dtype)
                    b[k].copy_(tensor)

            torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast("cuda", dtype=amp_dtype()):
            emb, tokens = model.spec.encode(b) if encoder is None else encoder(b)
        embs.append(emb[:len(part)].float().clone() if encoder is not None else emb.float())
        if not Q:
            continue
        spec_tok = (packed["spec_tok"][:len(part)] if encoder is not None else
                    b["spec_tok"][:len(part)].cpu().numpy())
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


def joint_functions(model: InverseModel, dtype, return_state: bool, capture: bool):
    """Reuse compiled callables across bounded extraction chunks."""
    key = (dtype, return_state, capture)
    cache = getattr(model, "_joint_functions", None)
    if cache is None:
        cache = model._joint_functions = {}
    if key in cache:
        return cache[key]
    mode = "reduce-overhead" if capture else "default"

    @torch.compile(dynamic=False, mode=mode, fullgraph=True)
    def molecules(batch):
        with torch.autocast("cuda", dtype=dtype):
            emb, states, valid = model.molecules(batch)
        return emb.float(), states, valid

    @torch.compile(dynamic=False, mode=mode, fullgraph=True)
    def pair_logits(qs, x_len, ann, kv, kv_valid, frag=None, fstat=None, fmask=None, alt=None):
        atoms = None if fmask is None else fragment_atoms(fmask)
        with torch.autocast("cuda", dtype=dtype):
            x = model.cross.queries(qs, ann, frag, fstat)
            x_valid = torch.arange(qs.shape[1], device=qs.device) < x_len[:, None]
            return model.cross(x, x_valid, kv, kv_valid, atoms, alt, return_state=return_state)

    @torch.compile(dynamic=False, mode=mode, fullgraph=True)
    def spectrum(batch):
        with torch.autocast("cuda", dtype=dtype):
            return model.spec.encode(batch)

    cache[key] = molecules, pair_logits, spectrum
    return cache[key]


@torch.no_grad()
def score_joint(model: InverseModel, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                device, workers: int, pair_sink=None, pair_skip=None, capture: bool = False, *,
                prepared=None, context=None, reduce: bool = True, threaded_prefetch: bool = False,
                domains: tuple[str, ...] | None = None) -> pl.DataFrame | None:
    """`score_candidates` for the graph tower: molecules embedded block by block (`JointBlocks`), every
    (spectrum, candidate) pair of a block scored by the retrieval score and the cross head.

    With `domains`, every pair is scored once per acquisition domain the spectra are conditioned as ("": each
    spectrum's own; `SpectrumEncoder.condition_domain_as`), sharing the domain-free work (collation and the molecule
    tower); the columns are suffixed by the domain ("own" for ""), and the model's conditioning is restored after.

    Optional pair_sink receives individual evidence before reductions. Extraction resumes can use
    pair_skip(item, spec_ids) to skip completed blocks; returned reductions then cover only processed
    pairs and must not be used as full candidate scores.
    """
    if pair_skip is not None and pair_sink is None:
        raise ValueError("block skipping is only valid for a resumable evidence sink")
    if domains is not None and (pair_sink is not None or not reduce or not domains):
        raise ValueError("domain-conditioned scoring reduces to columns; it has no pair sink")
    cross = model.cross is not None
    molecules, pair_logits, encoder = joint_functions(model, context.dtype if context else amp_dtype(), pair_sink is not None, capture)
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
        q = queries.select("qid", "spectra").explode("spectra").with_row_index("row")
        spec_ids = q["spectra"].to_numpy()
        spec_mz = []
        for sid in spec_ids:
            mz, intensity = spectrum_peaks(spectra, int(sid), cfg["max_peaks"])
            spec_mz.append(mz[cross_top(intensity, model.cfg.cross_peaks)] if cross else mz[:0])
        span = q.group_by("qid").agg(pl.col("row").min().alias("lo"), (pl.col("row").max() + 1).alias("hi"))
        per_cand = cands.select("qid").join(span, on="qid", how="left", maintain_order="left")
        assert per_cand["lo"].null_count() == 0, "candidates of queries without spectra"
        adducts = spectra.adducts
        assert (spectra.adduct_id[spec_ids] >= 0).all(), "spectra of unknown adducts cannot be annotated"
        deltas = np.stack([ion_deltas(int(adducts.charge[a]), float(adducts.carrier_mass[a])) for a in spectra.adduct_id[spec_ids]])
        blocks = JointBlocks(cands, per_cand["lo"].to_numpy(), per_cand["hi"].to_numpy(), spec_mz, deltas,
                             spectra.precursor_mz[spec_ids],
                             model.cfg.cross_peaks if cross else 0, model.cfg.fragment_cuts,
                             model.cfg.fragment_alternatives)
    else:
        blocks, spec_ids = prepared.blocks, prepared.spec_ids
    phase_start = begin_phase("spectrum")
    if domains is None:
        tags = ("",)
        encoded = [encode_query_spectra(model, spectra, spec_ids, cfg["max_peaks"], device,
                                        encoder=encoder if capture else None, context=context)[:3]]
    else:
        tags = tuple(f"_{d or 'own'}" for d in domains)
        assert len(set(tags)) == len(tags), "each domain once"
        served = model.spec.domain_as.clone()
        encoded = []
        try:
            for d in domains:
                model.spec.condition_domain_as(d)
                encoded.append(encode_query_spectra(model, spectra, spec_ids, cfg["max_peaks"], device,
                                                    encoder=encoder if capture else None, context=context)[:3])
        finally:
            model.spec.domain_as.copy_(served)
    end_phase("spectrum", phase_start)

    scale = model.scale().item()
    n = cands.height
    kinds = tuple(k + t for t in tags for k in (("inv", "xe", "joint") if cross else ("inv",)))
    sums = {k: torch.zeros(n, device=device) for k in kinds} if reduce else {}
    maxs = {k: torch.full((n,), -torch.inf, device=device) for k in kinds} if reduce else {}
    count = torch.zeros(n, device=device) if reduce else None
    shape = blocks.shape
    graph_d = model.cfg.graph_d
    # Keep the full-shape buffers pageable and the handoff bounded.
    wait_seconds = sink_seconds = collation_seconds = collation_cpu_seconds = 0.0
    n_pairs = 0
    if prepared is None:
        loader = block_items(blocks, workers, threaded=threaded_prefetch)
    else:
        def ready_items():
            nonlocal wait_seconds
            for i in range(len(blocks)):
                t = time.perf_counter()
                item = prepared.items[i].result() if prepared.items else blocks[i]
                wait_seconds += time.perf_counter()-t
                yield item
        loader = ready_items()
    ann = torch.from_numpy(blocks.ann).to(device) if cross else None
    with closing(loader):
        for item in tqdm(loader, total=len(blocks), desc="joint scores"):
            collation_seconds += item.get("collation_seconds", 0.0)
            collation_cpu_seconds += item.get("collation_cpu_seconds", 0.0)
            if pair_skip is not None and pair_skip(item, spec_ids):
                continue
            n_mols = sum(c for _, c in item["chunks"])
            emb = (context.buffer("emb", (n_mols, model.cfg.d_embed)) if context else
                   torch.empty(n_mols, model.cfg.d_embed, device=device))
            states = ((context.buffer("states", (n_mols, TOWER_TOKENS, graph_d)) if context else
                       torch.empty(n_mols, TOWER_TOKENS, graph_d, device=device)) if cross else None)
            valid = ((context.buffer("valid", (n_mols, TOWER_TOKENS), torch.bool) if context else
                      torch.empty(n_mols, TOWER_TOKENS, device=device, dtype=torch.bool)) if cross else None)
            a = 0
            phase_start = begin_phase("molecule")
            for buf, c in item["chunks"]:
                if capture:
                    torch.compiler.cudagraph_mark_step_begin()
                if context is None:
                    device_buf = buf.to(device, non_blocking=True)
                else:
                    device_buf = context.buffer("molecule_input", buf.shape, buf.dtype)
                    device_buf.copy_(buf)
                e, st, va = molecules(shape.views(device_buf))
                emb[a : a + c] = e[:c]
                if cross:
                    states[a : a + c], valid[a : a + c] = st[:c], va[:c]
                a += c
            end_phase("molecule", phase_start)
            phase_start = begin_phase("pair")
            cand_mol = item["cand_mol"].to(device)
            pc, ps = item["pair_cand"].to(device), item["pair_spec"].to(device)
            n_pairs += len(pc)
            mol = cand_mol[pc]
            scores = {}
            if cross:
                pa = item["pair_ann"].to(device)
                frag = fstat = fmask = None
                if model.cfg.fragment_cuts:
                    frag, fstat, fmask = item["frag"].to(device), item["fstat"].to(device), item["fmask"].to(device)
                alt = {k: v.to(device) for k, v in item.get("alternatives", {}).items() if k != "count"}
            for tag, (spec_emb, spec_q, spec_len) in zip(tags, encoded):
                scores["inv" + tag] = scale * (emb[mol] * spec_emb[ps]).sum(-1)
                if not cross:
                    continue
                xe = torch.empty(len(pc), device=device)
                final_state = torch.empty(len(pc), graph_d, device=device) if pair_sink is not None else None
                for b in range(0, len(pc), PAIR_CHUNK):
                    idx = torch.arange(b, b + PAIR_CHUNK, device=device).clamp(max=len(pc) - 1)  # padded with the last pair
                    m, s = mol[idx], ps[idx]
                    evidence = () if frag is None else (frag[idx], fstat[idx], fmask[idx])
                    if capture:
                        torch.compiler.cudagraph_mark_step_begin()
                    result = pair_logits(spec_q[s], spec_len[s], ann[pa[idx]], states[m], valid[m],
                                         *evidence, alt={k: v[idx] for k, v in alt.items()} if alt else None)
                    if pair_sink is not None:
                        result, state = result
                        final_state[b : b + PAIR_CHUNK] = state[: len(pc) - b]
                    xe[b : b + PAIR_CHUNK] = result[: len(pc) - b]
                scores["xe" + tag] = xe
                # the sum the training validation selects by (val_sum_mrr)
                scores["joint" + tag] = scores["inv" + tag] + xe
            dest = item["cand"].to(device)[pc]
            end_phase("pair", phase_start)
            if pair_sink is not None:
                sink_start = time.perf_counter()
                pair_sink(dest, torch.as_tensor(spec_ids, device=device)[ps], scores, final_state)
                sink_seconds += time.perf_counter()-sink_start
            if not reduce:
                continue
            count.index_add_(0, dest, torch.ones_like(scores["inv" + tags[0]]))
            for k, v in scores.items():
                sums[k].index_add_(0, dest, v)
                maxs[k].scatter_reduce_(0, dest, v, reduce="amax")
    if context is not None:
        torch.cuda.synchronize(device)
        context.last_timings = {"prepare_seconds": prepared.preparation_seconds,
                                "loader_wait_seconds": wait_seconds, "sink_seconds": sink_seconds,
                                "collation_worker_seconds": collation_seconds,
                                "collation_worker_cpu_seconds": collation_cpu_seconds,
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
    ap.add_argument("--threaded-prefetch", action="store_true", help="use bounded CPU threads for graph batch collation")
    args = ap.parse_args()
    if args.domain is not None and args.own_library:
        ap.error("--domain conditions test spectra; --own-library keeps every spectrum's own conditioning")
    device = torch.device("cuda")
    model, cfg = load_inverse(args.ckpt, device, args.unseen_lib, args.own_library, args.domain)
    columns = ["qid", "ik14", "smiles"] + (["formula"] if cfg["model"].get("mol_tower") == "graph" else [])
    cands = pl.read_parquet(args.candidates, columns=columns)
    queries = read_queries(args.queries)
    out = score_candidates(model, cfg, cands, queries, SpectrumStore(args.spectra), device,
                           threaded_prefetch=args.threaded_prefetch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
