"""Separable first-stage (A0) embeddings: every molecule's unit embedding computed once and every query spectrum's
once, so a bag's score over its whole served roster is one matrix product. `scale * mol @ spec` is the `inv_*`
score `casmi.inverse.score.score_joint` reports cell by cell (its mean over a bag's spectra is the product with
their mean embedding).

Catalogue structures are the isomer store's identity representatives, indexed densely in store order
(`dense = rep_cum[group] + row - group_off[group]`). The store orders formula groups by mass, so a bag's +-ppm
window is one contiguous dense range and every read is a slice. Their records are the inverse catalogue export's
(`casmi.inverse.catalogue`: the exact fingerprint and legacy graph records of the database drawings, by database
row), read in store order, which is database order up to a local permutation, so the reads are sequential.
Structures outside the store (library-only rows, edit products, writes) are embedded from the shared caches'
records (`fp_cache`, `graph_cache`), which `prepare` stages: a row of those caches is a random read of tens of GB
(a page fault a record, seconds a few thousand of them on a loaded host), done once outside the lease.

    uv run python -m casmi.inverse.embed prepare --pops enveda np DIR          # CPU, outside the lease
    uv run python -m casmi.inverse.embed embed DIR --ckpt CKPT                 # GPU (mlq)
    uv run python -m casmi.inverse.embed read DIR --regime R --splits SPLITS   # CPU
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.batchring import BatchRing
from casmi.chem import morgan_fingerprints
from casmi.device import amp_dtype
from casmi.e2s.isomers import IsomerStore
from casmi.inverse.catalogue import FORMAT, FP, GRAPH, KINDS, MANIFEST, restore_order, shard_columns, spans
from casmi.inverse.data import FingerprintStore, fp_cache
from casmi.inverse.novelty import max_tanimoto
from casmi.inverse.score import (
    TOWER_SHAPE,
    chunk_plan,
    collate_chunk,
    embed_spectra,
    joint_functions,
    load_inverse,
)
from casmi.molgraph import GraphStore, graph_cache
from casmi.roster import Roster
from casmi.spectra import SpectrumStore
from casmi.structure import featurise
from casmi.usage import Scope

ROOT = Path(__file__).resolve().parents[3]
EXPORT = ROOT / "data/kaggle/casmi-inverse-catalogue-v1"
BLOCK = 1 << 14  # molecules a chunk plan is made over (a tower chunk never spans two)
COMMIT = 256  # catalogue chunks between progress commits (~1M molecules)
IN_FLIGHT = 16  # embedded chunks queued for the writer (~4 MB each) before the loop waits on it


def offsets(lengths: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


class Export:
    """The inverse catalogue export as records by database row, bound to the database the isomer store was built
    from (the export's `catalogue_sha256` is that file's digest)."""

    def __init__(self, root: Path, database_sha256: str):
        raw = (root / MANIFEST).read_bytes()
        self.manifest = json.loads(raw)
        if self.manifest["format"] != FORMAT:
            raise ValueError(f"{root} is not a {FORMAT} export")
        if self.manifest["catalogue_sha256"] != database_sha256:
            raise ValueError("the catalogue export is of another database than the isomer store's")
        self.root, self.sha256 = root, hashlib.sha256(raw).hexdigest()
        self.shards = self.manifest["shards"]
        self.ends = np.cumsum([s["rows"] for s in self.shards], dtype=np.int64)

    def records(self, rows: np.ndarray) -> tuple[FingerprintStore, GraphStore]:
        """Stores whose row i holds database row rows[i]'s fingerprint and graph records."""
        which = np.searchsorted(self.ends, rows, side="right")
        out = []
        for kind in (KINDS[FP], KINDS[GRAPH]):
            parts = []
            for shard in np.unique(which):
                pos = np.flatnonzero(which == shard)
                spec = self.shards[shard]
                columns = shard_columns(self.root / spec["path"], kind, spec["rows"])
                parts.append((pos, columns, *spans(columns, rows[pos] - (self.ends[shard - 1] if shard else 0))))
            values, lengths = restore_order(parts, len(rows), kind[1:])
            out.append((values, offsets(lengths["off"])))
        (fp, fp_off), (graph, graph_off) = out
        return FingerprintStore(fp["idx"], fp["val"], fp_off), GraphStore(graph["idx"], graph_off)

    def sizes(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Graph tokens (heavy atoms + 1) and fingerprint entries of database rows' records, from the offsets and
        each graph record's header alone: what `chunk_plan` needs, without reading the records."""
        which = np.searchsorted(self.ends, rows, side="right")
        tokens, entries = np.empty(len(rows), np.int64), np.empty(len(rows), np.int64)
        for shard in np.unique(which):
            pos = np.flatnonzero(which == shard)
            spec = self.shards[shard]
            local = rows[pos] - (self.ends[shard - 1] if shard else 0)
            fp = shard_columns(self.root / spec["path"], KINDS[FP], spec["rows"])
            graph = shard_columns(self.root / spec["path"], KINDS[GRAPH], spec["rows"])
            entries[pos] = fp["off"][local + 1] - fp["off"][local]
            tokens[pos] = np.asarray(graph["idx"][graph["off"][local]], np.int64) + 1
        return tokens, entries


class Dense:
    """The isomer store's identity representatives in store order: dense index <-> isomer row <-> database row."""

    def __init__(self, store: IsomerStore):
        self.group_off = np.asarray(store.group_off, np.int64)
        self.rep_cum = offsets(np.asarray(store.group_rep, np.int64))
        self.db_row = store.db_row  # memory-mapped

    def __len__(self) -> int:
        return int(self.rep_cum[-1])

    def rows(self, dense: np.ndarray) -> np.ndarray:
        g = np.searchsorted(self.rep_cum, dense, side="right") - 1
        return self.group_off[g] + dense - self.rep_cum[g]

    def of_rows(self, rows: np.ndarray) -> np.ndarray:
        """Dense index of representative rows (-1 for a row that is not a representative)."""
        g = np.searchsorted(self.group_off, rows, side="right") - 1
        d = self.rep_cum[g] + rows - self.group_off[g]
        return np.where(d < self.rep_cum[g + 1], d, -1)


def merge(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Disjoint sorted dense ranges covering [lo, hi) ranges, with each range's first output position:
    (k, 3) rows of (start, stop, out)."""
    order = np.argsort(lo, kind="stable")
    merged: list[list[int]] = []
    for a, b in zip(lo[order].tolist(), hi[order].tolist(), strict=True):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    spans_ = np.array(merged, np.int64).reshape(-1, 2)
    return np.column_stack([spans_, offsets(spans_[:, 1] - spans_[:, 0])[:-1]])


def dense_of(ranges: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Dense representatives at output positions `out` of disjoint `ranges` (`merge`)."""
    k = np.searchsorted(ranges[:, 2], out, side="right") - 1
    return ranges[k, 0] + out - ranges[k, 2]


def catalogue_plan(dense: Dense, export: Export, ranges: np.ndarray, workers: int) -> np.ndarray:
    """Boundaries (output positions) of the catalogue's tower chunks: `chunk_plan` over each BLOCK of output rows,
    from the records' sizes alone (`Export.sizes`), so the job's loader items are whole chunks known in advance."""
    total = int((ranges[:, 1] - ranges[:, 0]).sum())

    def block(a: int) -> np.ndarray:
        b = min(a + BLOCK, total)
        tokens, entries = export.sizes(np.asarray(dense.db_row[dense.rows(dense_of(ranges, np.arange(a, b)))], np.int64))
        return a + chunk_plan(TOWER_SHAPE, tokens, entries)[:-1]

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(block, range(0, total, BLOCK)))
    return np.concatenate([*parts, [total]]).astype(np.int64)


class Chunks:
    """Tower chunks of output rows `plan[j]`..`plan[j + 1]` (j >= `start`), each collated into a ring slot
    (`BatchRing`) by `records(a, b)`: the fingerprint and graph stores holding rows a..b in order. The tower shape is
    static, so every slot is one batch's bytes."""

    def __init__(self, plan: np.ndarray, records: Callable[[int, int], tuple[FingerprintStore, GraphStore]],
                 start: int = 0):
        self.plan, self.records, self.start = plan, records, start
        self.n_items = len(plan) - 1

    def ring(self, workers: int, device: torch.device) -> BatchRing:
        nbytes = TOWER_SHAPE.layout()[1]
        return BatchRing(np.full(self.n_items - self.start, nbytes, np.int64), self.fill, workers, device)

    def span(self, j: int) -> tuple[int, int]:
        """Item j's output rows."""
        return int(self.plan[self.start + j]), int(self.plan[self.start + j + 1])

    def fill(self, j: int, buf: np.ndarray) -> None:
        a, b = self.span(j)
        fps, graphs = self.records(a, b)
        n = np.arange(b - a)
        collate_chunk(TOWER_SHAPE, fps, graphs, n, n, out=buf)


def catalogue_chunks(dense: Dense, export: Export, ranges: np.ndarray, plan: np.ndarray, start: int = 0) -> Chunks:
    """The representatives of `ranges` in output order, from the export's records."""

    def records(a: int, b: int) -> tuple[FingerprintStore, GraphStore]:
        rows = dense.rows(dense_of(ranges, np.arange(a, b)))
        return export.records(np.asarray(dense.db_row[rows], np.int64))

    return Chunks(plan, records, start)


def store_chunks(fps: FingerprintStore, graphs: GraphStore) -> Chunks:
    """Every row of in-memory stores (row i of both), planned as one sequence."""
    rows = np.arange(len(fps))

    def records(a: int, b: int) -> tuple[FingerprintStore, GraphStore]:
        return fps.take(rows[a:b]), graphs.take(rows[a:b])

    return Chunks(chunk_plan(TOWER_SHAPE, graphs.atoms(rows) + 1, fps.lengths(rows)), records)


def stage_records(fp_row: np.ndarray, graph_row: np.ndarray, path: Path) -> None:
    """The shared caches' records of these rows as one file (row i = rows[i]), read where the reads cost nothing to a
    lease. The caches are opened here, after the rows were resolved (resolving appends a miss to them)."""
    fps = FingerprintStore.cached(fp_cache()).take(fp_row)
    graphs = GraphStore.cached(graph_cache()).take(graph_row)
    np.savez(path, fp_idx=fps.idx, fp_val=fps.val, fp_off=fps.off, graph_data=graphs.data, graph_off=graphs.off)


def staged_records(path: Path) -> tuple[FingerprintStore, GraphStore]:
    with np.load(path) as z:
        return FingerprintStore(z["fp_idx"], z["fp_val"], z["fp_off"]), GraphStore(z["graph_data"], z["graph_off"])


@dataclass
class Pending:
    """An item's embeddings on their way to pinned host memory; `ready` is recorded after the copy (None on the
    CPU, where the copy is done)."""

    host: torch.Tensor
    ready: torch.cuda.Event | None

    def numpy(self) -> np.ndarray:
        if self.ready is not None:
            self.ready.synchronize()
        return self.host.numpy()


class Embedder:
    """The tower forward compiled once for the static tower shape (CUDA-graph replays on the GPU), unit embeddings
    returned in fp16 without waiting for them (`Pending`), so the device runs one item while the host queues the
    next. Records the device time per chunk (CUDA events), the host time spent queueing, and the time waiting for
    collated items."""

    def __init__(self, model, device):
        self.model, self.device = model, device
        self.molecules = joint_functions(model, amp_dtype(device), False, True)[0]
        self.d = model.cfg.d_embed
        self.host_seconds = self.wait = 0.0
        self.spans: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.count = 0

    def _event(self) -> torch.cuda.Event | None:
        if self.device.type != "cuda":
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    @torch.no_grad()
    def __call__(self, buf: torch.Tensor, n: int) -> Pending:
        """The first `n` molecules of the collated tower batch `buf`: a ring slot, page-locked for a CUDA device, so
        the copy in is a direct transfer, and the ring reuses the slot only once that copy has run."""
        t = time.perf_counter()
        start = self._event()
        torch.compiler.cudagraph_mark_step_begin()
        emb, _, _ = self.molecules(TOWER_SHAPE.views(buf.to(self.device, non_blocking=True)))
        host = torch.empty(n, self.d, dtype=torch.float16, pin_memory=start is not None)
        host.copy_(emb[:n], non_blocking=True)  # cast on the device, then out of the graph's buffer before its next replay
        ready = self._event()
        if start is not None:
            self.spans.append((start, ready))
        self.host_seconds += time.perf_counter() - t
        self.count += len(host)
        return Pending(host, ready)

    def items(self, chunks: Chunks, workers: int):
        """(item, output rows a..b, embeddings) of every chunk, collated by `workers` ring processes; the time spent
        waiting for them counts as loader wait."""
        ring = chunks.ring(workers, self.device)
        try:
            for j, buf in ring:
                a, b = chunks.span(j)
                yield chunks.start + j, a, self(buf, b - a)
        finally:
            self.wait += ring.waited

    def timings(self) -> dict:
        """On the GPU, `tower_seconds` is the device time from each chunk's copy in to its copy out; on the CPU, the
        forward's wall time."""
        if self.spans:
            torch.cuda.synchronize(self.device)
            tower = sum(a.elapsed_time(b) for a, b in self.spans) / 1e3
        else:
            tower = self.host_seconds
        return {"molecules": self.count, "tower_seconds": tower, "host_queue_seconds": self.host_seconds,
                "loader_wait_seconds": self.wait, "molecules_per_tower_second": self.count / max(tower, 1e-9)}


class RowWriter:
    """Writes embedded items into rows of a .npy file from one thread, in submission order, so the loop goes on to
    the next item while an item is written (B0 spent ~110 s of its 615 s writing 22.8 GB in the loop). Each item's
    `commit` runs after its write and every earlier one is on disk (`fdatasync`). At most IN_FLIGHT items wait."""

    def __init__(self, path: Path, header: int, row_bytes: int):
        self.fd = os.open(path, os.O_WRONLY)
        self.header, self.row_bytes = header, row_bytes
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="row-writer")
        self.pending: deque[Future] = deque()
        self.write_seconds = self.blocked_seconds = 0.0
        self.failed = False  # set by a failed write: no later item is written or committed past it

    def __enter__(self) -> RowWriter:
        return self

    def put(self, row: int, item: Pending, commit: Callable[[], None] | None = None) -> None:
        t = time.perf_counter()
        while len(self.pending) >= IN_FLIGHT:
            self.pending.popleft().result()
        self.blocked_seconds += time.perf_counter() - t
        self.pending.append(self.pool.submit(self._write, row, item, commit))

    def _write(self, row: int, item: Pending, commit: Callable[[], None] | None) -> None:
        if self.failed:
            raise RuntimeError("an earlier write failed")
        try:
            view = memoryview(np.ascontiguousarray(item.numpy())).cast("B")
            t = time.perf_counter()
            at, done = self.header + row * self.row_bytes, 0
            while done < len(view):
                done += os.pwrite(self.fd, view[done:], at + done)
            if commit is not None:
                os.fdatasync(self.fd)
                commit()
            self.write_seconds += time.perf_counter() - t
        except BaseException:
            self.failed = True
            raise

    def __exit__(self, kind, *_) -> None:
        try:
            if kind is None:
                t = time.perf_counter()
                while self.pending:
                    self.pending.popleft().result()
                os.fdatasync(self.fd)
                self.blocked_seconds += time.perf_counter() - t
        finally:
            self.pool.shutdown(cancel_futures=True)
            os.close(self.fd)

    def timings(self) -> dict:
        return {"write_seconds": self.write_seconds, "loop_blocked_on_writes_seconds": self.blocked_seconds}


def embed_catalogue(embedder: Embedder, dense: Dense, export: Export, ranges: np.ndarray, plan: np.ndarray, out: Path,
                    workers: int, checkpoint_sha256: str) -> dict:
    """Embeddings of every representative in `ranges` into out/catalogue.npy (row = range out + offset), chunk by
    chunk of `plan`, resumable from out/catalogue.json (the chunks committed, in order), which binds the file to its
    rows, plan and checkpoint."""
    total = int((ranges[:, 1] - ranges[:, 0]).sum())
    path, progress = out / "catalogue.npy", out / "catalogue.json"
    fresh = {"items": 0, "rows": total, "chunks": len(plan) - 1, "d": embedder.d, "checkpoint_sha256": checkpoint_sha256}
    bound = ("rows", "chunks", "d", "checkpoint_sha256")
    state = json.loads(progress.read_text()) if progress.exists() else fresh
    if {k: state.get(k) for k in bound} != {k: fresh[k] for k in bound}:
        raise ValueError(f"{progress} is of other ranges or another checkpoint: {state}")
    if path.exists() and not progress.exists():
        raise ValueError(f"{path} exists without its progress record")
    emb = np.lib.format.open_memmap(path, mode="r+" if progress.exists() else "w+", dtype=np.float16,
                                    shape=(total, embedder.d))  # creates the file, or checks its header
    if emb.shape != (total, embedder.d) or emb.dtype != np.float16:
        raise ValueError(f"{path} has shape {emb.shape} {emb.dtype}")
    header = emb.offset
    del emb
    chunks = catalogue_chunks(dense, export, ranges, plan, state["items"])
    started = time.perf_counter()
    with RowWriter(path, header, embedder.d * 2) as writer:
        for i, a, emb in embedder.items(chunks, workers):
            done = i + 1
            commit = None
            if done % COMMIT == 0 or done == chunks.n_items:
                def commit(done=done):
                    write_durably(progress, json.dumps(state | {"items": done}) + "\n")
            writer.put(a, emb, commit)
    return {"rows": total, "items": chunks.n_items, "resumed_at": state["items"],
            "seconds": time.perf_counter() - started, **writer.timings()}


def write_durably(path: Path, text: str) -> None:
    """Replaces `path` with `text` atomically and durably: a crash leaves the old content or the new."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def provenance(roster_dir: Path, pop: str, columns: list[str], qids: tuple[int, int] | None = None) -> pl.DataFrame:
    """A population's served roster, one row per (bag, identity), as roster provenance materialises it."""
    scan = pl.scan_parquet(roster_dir / "provenance" / f"{pop}.parquet")
    if qids is not None:
        scan = scan.filter(pl.col("qid").is_between(*qids))
    return scan.select(columns).collect()


def out_rows(ranges: np.ndarray, dense: np.ndarray) -> np.ndarray:
    """Positions in catalogue.npy of dense representatives, which `ranges` must cover."""
    k = np.searchsorted(ranges[:, 0], dense, side="right") - 1
    if (dense < 0).any() or (k < 0).any() or (dense >= ranges[k, 1]).any():
        raise ValueError("representatives outside the embedded ranges")
    return ranges[k, 2] + dense - ranges[k, 0]


def prepare(roster_dir: Path, pops: list[str], out: Path, qids: np.ndarray | None = None, workers: int = 4,
            export_root: Path = EXPORT) -> None:
    """Everything the GPU job reads, staged outside it: the bags (`qids` of `pops`, default all) with their scans'
    spectrum rows, the dense ranges to embed (their +-ppm windows and truth formulas), and their roster rows outside
    the catalogue with their shared-cache rows (a cache miss computed here, not in the lease) and records
    (`stage_records`), and the catalogue's tower chunks (`catalogue_plan`, bound to the export by its digest). Checks
    that every catalogue row of their provenance is covered."""
    out.mkdir(parents=True, exist_ok=True)
    with Scope() as scope:
        roster = Roster.open(roster_dir)
        bags = roster.queries().filter(pl.col("pop").is_in(pops)).select(
            "qid", "pop", "mol_id", "key", "scans", "win_lo", "win_hi", "tgroup", "truth_row")
        if qids is not None:
            bags = bags.filter(pl.col("qid").is_in(qids))
        dense = Dense(roster.store)
        rep_cum = dense.rep_cum
        tg = bags["tgroup"].to_numpy()
        ranges = merge(np.concatenate([rep_cum[bags["win_lo"].to_numpy()], rep_cum[tg[tg >= 0]]]),
                       np.concatenate([rep_cum[bags["win_hi"].to_numpy()], rep_cum[tg[tg >= 0] + 1]]))
        other: set[str] = set()
        mine = pl.col("qid").is_in(bags["qid"].implode())
        for pop in pops:
            scan = pl.scan_parquet(roster_dir / "provenance" / f"{pop}.parquet").filter(mine)
            cat = scan.filter(pl.col("cat_row") >= 0).select("cat_row").collect()["cat_row"].to_numpy()
            out_rows(ranges, dense.of_rows(cat))
            other.update(scan.filter(pl.col("cat_row") < 0).select(pl.col("smiles").unique()).collect()["smiles"].to_list())
        smiles = pl.Series("smiles", sorted(other), dtype=pl.String)
        rows = featurise.ensure(smiles, ("drawn", "fp", "molgraph"), workers=workers)
        others = pl.DataFrame([smiles]).with_row_index("other").with_columns(
            fp_row=pl.Series(rows["fp"]), graph_row=pl.Series(rows["molgraph"]))
        stage_records(others["fp_row"].to_numpy(), others["graph_row"].to_numpy(), out / "other_records.npz")
        n_scans = bags["scans"].list.len().to_numpy()
        bags = bags.with_columns(scan_lo=pl.Series(offsets(n_scans)[:-1]), scan_hi=pl.Series(offsets(n_scans)[1:]))
        export = Export(export_root, roster.store.meta["database"]["sha256"])
        plan = catalogue_plan(dense, export, ranges, workers)
        np.save(out / "ranges.npy", ranges)
        np.save(out / "chunks.npy", plan)
        others.write_parquet(out / "other.parquet")
        bags.write_parquet(out / "bags.parquet")
    (out / "prepare.json").write_text(json.dumps({
        "roster": str(roster_dir), "pops": pops, "bags": bags.height, "catalogue_rows": int((ranges[:, 1] - ranges[:, 0]).sum()),
        "ranges": len(ranges), "chunks": len(plan) - 1, "export": str(export_root), "export_sha256": export.sha256,
        "other_rows": others.height, "spectra": int(n_scans.sum()),
        "isomer_build": roster.store.meta["build"], "provenance_manifest_sha256": hashlib.sha256(
            (roster_dir / "provenance/manifest.json").read_bytes()).hexdigest(), "usage": scope.report()}, indent=1) + "\n")


def embed(d: Path, ckpt: Path, device: torch.device, workers: int, export_root: Path = EXPORT) -> None:
    """The GPU job over a `prepare`d directory: catalogue, other-row and spectrum embeddings and the manifest. Raw
    outputs are written as they are computed; nothing is post-processed in the lease."""
    prep = json.loads((d / "prepare.json").read_text())
    with Scope() as scope:
        roster = Roster.open(prep["roster"])
        export = Export(export_root, roster.store.meta["database"]["sha256"])
        if export.sha256 != prep["export_sha256"]:
            raise ValueError("the catalogue's chunk plan was made from another export")
        ranges, plan = np.load(d / "ranges.npy"), np.load(d / "chunks.npy")
        fps, graphs = staged_records(d / "other_records.npz")
        bags = pl.read_parquet(d / "bags.parquet")
        digest = checkpoint_digest(ckpt)
        model, cfg = load_inverse(ckpt, device)
        embedder = Embedder(model, device)
        timings = {"catalogue": embed_catalogue(embedder, Dense(roster.store), export, ranges, plan, d, workers, digest)}
        t = time.perf_counter()
        other = np.empty((len(fps), embedder.d), np.float16)
        for _, a, emb in embedder.items(store_chunks(fps, graphs), workers):
            other[a : a + len(emb.host)] = emb.numpy()
        np.save(d / "other.npy", other)
        timings["other"] = {"rows": len(fps), "seconds": time.perf_counter() - t}
        t = time.perf_counter()
        scans = bags["scans"].explode().to_numpy().astype(np.int64)
        np.save(d / "spectra.npy", embed_spectra(model, SpectrumStore(), scans, cfg["max_peaks"], device).cpu().numpy())
        timings["spectra"] = {"rows": len(scans), "seconds": time.perf_counter() - t}
        timings["tower"] = embedder.timings()
    manifest = prep | {"checkpoint": str(ckpt), "checkpoint_sha256": digest,
                       "scale": float(model.scale().item()), "d_embed": embedder.d, "dtype": "float16 unit embeddings",
                       "compute": str(amp_dtype(device)), "device": str(device),
                       "conditioning": "load_inverse defaults (unseen library, serve domain)",
                       "export": str(export_root), "export_sha256": export.sha256, "workers": workers,
                       "timings": timings, "usage": scope.report(), "prepare_usage": prep["usage"]}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(timings, indent=1))


KS = (25, 100, 500, 1000, 2000, 3000, 5000, 10000, 20000)
ORIGIN_BITS = {"catalogue": 1, "edit": 2, "write": 4, "library": 8}  # roster provenance `origin_bits`
BANDS = ("<.4", ".4-.6", ".6-.8", ">=.8")
CHUNK_QIDS = 100  # provenance row groups hold 100 bags


def familiarity(bags: pl.DataFrame, splits: Path, workers: int) -> np.ndarray:
    """Each bag truth's largest Morgan r2 Tanimoto to a training structure of another metric key, training being
    the corpus structures the regime's splits do not exclude (`casmi.inverse.novelty`)."""
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "smiles"])
    train = structures.filter(~pl.col("mol_id").is_in(np.load(splits / "train_excluded_mols.npy")))
    truths = bags.select("mol_id").join(structures, on="mol_id", how="left", maintain_order="left")
    keys = pl.concat([truths["key"], train["key"]]).fill_null("").cast(pl.Categorical).to_physical().to_numpy()
    q = morgan_fingerprints(truths["smiles"].to_list(), workers)
    r = morgan_fingerprints(train["smiles"].to_list(), workers)
    return max_tanimoto(q, np.ascontiguousarray(r), keys[: truths.height].astype(np.int64),
                        keys[truths.height :].astype(np.int64))


def bag_ranks(rows: pl.DataFrame, emb: np.ndarray, spectra: np.ndarray, truth_emb: int,
              truth_row: int) -> tuple[dict, np.ndarray]:
    """The truth's rank among one bag's roster rows (`rows`: emb row, cat_row, origins, in_truth_formula, is_truth)
    under the mean and the max over its spectra of the dot product, and who outranks it. Per origin: rivals of that
    origin (`n_<origin>`, `*_above_<origin>`; a row may carry several origins) and rivals of no other origin
    (`n_only_<origin>`, `*_above_only_<origin>`: the rows the roster would lose without that source). Also returns
    which rows outrank it under the mean.

    A truth the served roster lacks (its formula outside the window) is ranked by its own catalogue embedding
    (`truth_emb`, isomer row `truth_row`) against every roster row: the model's rank, which a served recall@K counts
    as a miss (`truth_in_roster` false). A tie with the truth counts against it for a row of a lower catalogue row or
    outside the catalogue (`refit_window_recall`'s rule, pessimistic for the latter)."""
    is_truth = rows["is_truth"].to_numpy()
    if is_truth.sum() > 1:
        raise ValueError("a bag has at most one truth identity")
    present = bool(is_truth.any())
    cat = rows["cat_row"].to_numpy()
    origins = rows["origins"].to_numpy()
    tf = rows["in_truth_formula"].to_numpy()
    e = emb[rows["emb"].to_numpy()].astype(np.float32)
    if present:
        t = int(np.flatnonzero(is_truth)[0])
        rival = ~is_truth
        t_vec, t_cat, t_origins = e[t], int(cat[t]), int(origins[t])
    else:
        rival = np.ones(len(rows), bool)
        t_vec, t_cat, t_origins = emb[truth_emb].astype(np.float32), truth_row, ORIGIN_BITS["catalogue"]
    out = {"truth_in_roster": present, "truth_origins": t_origins, "truth_row_agrees": t_cat == truth_row,
           "n": int(rival.sum()), "n_tf": int((rival & tf).sum())}
    for bit_name, bit in ORIGIN_BITS.items():
        out[f"n_{bit_name}"] = int((rival & ((origins & bit) != 0)).sum())
        out[f"n_only_{bit_name}"] = int((rival & (origins == bit)).sum())
    scores, t_scores = e @ spectra.T, t_vec @ spectra.T
    outranks = {}
    for name, s, st in (("mean", scores.mean(1), t_scores.mean()), ("max", scores.max(1), t_scores.max())):
        above = outranks[name] = rival & ((s > st) | ((s == st) & ((cat < t_cat) | (cat < 0))))
        out[f"{name}_rank"] = int(above.sum()) + 1
        out[f"{name}_ties"] = int((rival & (s == st)).sum())
        out[f"{name}_above_tf"] = int((above & tf).sum())
        for bit_name, bit in ORIGIN_BITS.items():
            out[f"{name}_above_{bit_name}"] = int((above & ((origins & bit) != 0)).sum())
            out[f"{name}_above_only_{bit_name}"] = int((above & (origins == bit)).sum())
    return out, outranks["mean"]


def interval(hit: np.ndarray, idx: np.ndarray) -> list[float]:
    lo, hi = np.percentile(hit[idx].mean(1), [5, 95])
    return [round(float(hit.mean()), 4), round(float(lo), 4), round(float(hi), 4)]


def summarise(g: pl.DataFrame, score: str, rng: np.random.Generator, boot: int = 2000) -> dict:
    """Served recall@K (`@K`: the truth is in the roster and ranks within K) and the model's (`model@K`: the truth's
    own embedding ranks within K of the roster), with query-bootstrap 90% intervals; where the lost truths' (model
    rank > 1,000) outrankers come from."""
    rank = g[f"{score}_rank"].to_numpy()
    served = g["truth_in_roster"].to_numpy()
    idx = rng.integers(0, len(rank), (boot, len(rank)))
    r = {"n": g.height, "truth_in_roster": round(float(served.mean()), 4), "median_roster": float(g["n"].median())}
    for k in KS:
        r[f"@{k}"] = interval((rank <= k) & served, idx)
    for k in KS:
        r[f"model@{k}"] = interval(rank <= k, idx)
    lost = g.filter(pl.col(f"{score}_rank") > 1000)
    if lost.height:
        above = lost[f"{score}_rank"] - 1
        enrich = {}
        for kind, num, den in [("truth_formula", f"{score}_above_tf", "n_tf")] + [
                (b, f"{score}_above_{b}", f"n_{b}") for b in ORIGIN_BITS]:
            if lost[den].sum() == 0:
                continue
            share = lost[num] / above
            base = lost[den] / lost["n"]
            enrich[kind] = {"outranker_share": round(float(lost[num].sum() / above.sum()), 3),
                            "rival_share": round(float(lost[den].sum() / lost["n"].sum()), 3),
                            "median_query_ratio": round(float((share / base).drop_nans().median() or 0), 3)}
        r["lost@1000"] = {"n": lost.height, "enrichment": enrich,
                          "rank_quartiles": [int(x) for x in np.percentile(lost[f"{score}_rank"].to_numpy(), [25, 50, 75])],
                          "rank_share_of_roster_median": round(float((lost[f"{score}_rank"] / lost["n"]).median()), 3),
                          "top10_bag_share_of_outrankers": round(float(np.sort(above.to_numpy())[::-1][:10].sum() / above.sum()), 3)}
    return r


ROSTER_COLUMNS = ["qid", "cat_row", "ik14", "smiles", "origins", "in_truth_formula", "is_truth"]


def read(args) -> None:
    d = args.dir
    manifest = json.loads((d / "manifest.json").read_text())
    with Scope() as scope:
        roster_dir = Path(manifest["roster"])
        roster = Roster.open(roster_dir)
        dense = Dense(roster.store)
        ranges = np.load(d / "ranges.npy")
        catalogue = np.load(d / "catalogue.npy", mmap_mode="r")
        other = pl.read_parquet(d / "other.parquet", columns=["other", "smiles"])
        other_emb = np.load(d / "other.npy")
        base = len(catalogue)  # table position of other row 0
        spectra = np.load(d / "spectra.npy")
        bags = pl.read_parquet(d / "bags.parquet")
        if (bags["truth_row"] < 0).any():
            raise ValueError("a bag's truth is outside the catalogue; its model rank needs its own embedding")
        bags = bags.with_columns(truth_pos=pl.Series(out_rows(ranges, dense.of_rows(bags["truth_row"].to_numpy()))))
        empty = pl.DataFrame(schema={**provenance(roster_dir, manifest["pops"][0], ROSTER_COLUMNS, (0, -1)).schema,
                                     "emb": pl.Int64})
        per_bag, outranking = [], []
        for pop in manifest["pops"]:
            mine = bags.filter(pl.col("pop") == pop).sort("qid")
            for a in range(int(mine["qid"].min()), int(mine["qid"].max()) + 1, CHUNK_QIDS):
                chunk = mine.filter(pl.col("qid").is_between(a, a + CHUNK_QIDS - 1))
                if chunk.is_empty():
                    continue
                rows = provenance(roster_dir, pop, ROSTER_COLUMNS, (a, a + CHUNK_QIDS - 1)).filter(
                    pl.col("qid").is_in(chunk["qid"].implode())).join(other, on="smiles", how="left", maintain_order="left")
                cat = rows["cat_row"].to_numpy()
                inside = cat >= 0
                if (~inside & rows["other"].is_null().to_numpy()).any():
                    raise ValueError("roster rows outside the catalogue were not embedded")
                pos = np.empty(len(cat), np.int64)
                pos[inside] = out_rows(ranges, dense.of_rows(cat[inside]))
                pos[~inside] = base + rows["other"].to_numpy()[~inside]
                # One gather per chunk: its catalogue rows are a few contiguous windows (plus truth formulas).
                need = np.unique(np.concatenate([pos, chunk["truth_pos"].to_numpy()]))
                table = np.concatenate([np.asarray(catalogue[need[need < base]]), other_emb[need[need >= base] - base]])
                rows = rows.drop("smiles", "other").with_columns(emb=pl.Series(np.searchsorted(need, pos)))
                groups = {q: g for (q,), g in rows.group_by("qid", maintain_order=True)}
                for qid, lo, hi, t_pos, t_row in chunk.select("qid", "scan_lo", "scan_hi", "truth_pos", "truth_row").iter_rows():
                    g = groups.get(qid, empty)
                    ranks, above = bag_ranks(g, table, spectra[lo:hi], int(np.searchsorted(need, t_pos)), t_row)
                    per_bag.append({"qid": qid, **ranks})
                    if args.outrankers:
                        outranking.append(g.filter(above).select("qid", "ik14", "cat_row", "origins"))
        per_bag = pl.DataFrame(per_bag).join(bags.select("qid", "pop", "mol_id"), on="qid", how="left")
        if per_bag.height != bags.height or per_bag["qid"].n_unique() != bags.height:
            raise ValueError(f"read {per_bag.height} bags of {bags.height}")
        nn = familiarity(bags, Path(args.splits), args.workers)
        per_bag = per_bag.join(bags.select("qid").with_columns(train_nn=pl.Series(nn)), on="qid").with_columns(
            band=pl.col("train_nn").cut([0.4, 0.6, 0.8], labels=list(BANDS), left_closed=True))
        per_bag.write_parquet(d / "read_per_bag.parquet")
        if args.outrankers:
            pl.concat(outranking).write_parquet(d / "read_outrankers.parquet")
        rng = np.random.default_rng(0)
        res = {"regime": args.regime, "splits": str(args.splits), "checkpoint": manifest["checkpoint"],
               "checkpoint_sha256": manifest.get("checkpoint_sha256"),
               "truth_row_disagreements": int((~per_bag["truth_row_agrees"]).sum())}
        for score in ("mean", "max"):
            res[score] = {}
            for (pop,), g in per_bag.group_by("pop", maintain_order=True):
                res[score][str(pop)] = {"all": summarise(g, score, rng),
                                        "band": {str(k[0]): summarise(gb, score, rng)
                                                 for k, gb in g.group_by("band", maintain_order=True)},
                                        "truth_origins": {str(k[0]): summarise(gb, score, rng)
                                                          for k, gb in g.group_by("truth_origins", maintain_order=True)}}
    res["usage"] = scope.report()
    (d / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({p: {k: v for k, v in res["mean"][p]["all"].items() if k != "lost@1000"} for p in res["mean"]},
                     indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="stage a GPU job's inputs for roster bags (CPU)")
    p.add_argument("--roster", type=Path, default=ROOT / "data/roster/v2")
    p.add_argument("--pops", nargs="+", default=["enveda", "np"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--export", type=Path, default=EXPORT)
    p.add_argument("out", type=Path)
    e = sub.add_parser("embed", help="embed a prepared directory (GPU)")
    e.add_argument("dir", type=Path)
    e.add_argument("--ckpt", type=Path, required=True)
    e.add_argument("--export", type=Path, default=EXPORT)
    e.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("read", help="recall of an embedded directory's bags over their served rosters (CPU)")
    r.add_argument("dir", type=Path)
    r.add_argument("--regime", required=True, help="the checkpoint's training regime, recorded with every read")
    r.add_argument("--splits", type=Path, required=True, help="the regime's splits (training proximity bands)")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--outrankers", action="store_true",
                   help="also write every roster row that outranks its bag's truth under the mean score")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args.roster, args.pops, args.out, workers=args.workers, export_root=args.export)
    elif args.cmd == "embed":
        embed(args.dir, args.ckpt, torch.device("cuda"), args.workers, args.export)
    else:
        read(args)


if __name__ == "__main__":
    main()
