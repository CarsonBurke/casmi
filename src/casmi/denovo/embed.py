"""Resumable inverse molecule embeddings; content bindings and compiled BF16 execution."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

from casmi.denovo.prepare_hash import digest
from casmi.inverse.data import FingerprintStore, InverseShape, MolBatch, _fp_chunk, pack_first_fit
from casmi.inverse.score import load_inverse
from casmi.molgraph import GraphStore, _graph_chunk

MOL_CHUNK, GRAPH_ROWS, GRAPH_ROW_LEN, MOL_ENTRIES = 4096, 1024, 136, 4096 * 320


def tower_shape() -> InverseShape:
    """The static shape of a molecules-only tower batch (`tower_batches`)."""
    return InverseShape(spectra=1, rows=1, row_len=8, peaks=1, mols=MOL_CHUNK + 1, entries=MOL_ENTRIES, ce_values=1,
                        graph_rows=GRAPH_ROWS, graph_row_len=GRAPH_ROW_LEN)


def tower_batches(fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray, graph_rows: np.ndarray,
                  shape: InverseShape) -> list[tuple[torch.Tensor, int]]:
    """Collated tower batches of these molecules, in order: greedily as many as fit MOL_CHUNK slots,
    the fingerprint entries and (first-fit decreasing) the token rows."""
    tokens = graphs.atoms(graph_rows) + 1
    entries = fps.lengths(fp_rows)
    out, a = [], 0
    while a < len(fp_rows):
        b = min(a + MOL_CHUNK, len(fp_rows))
        b = a + max(1, min(np.searchsorted(np.cumsum(tokens[a:b]), GRAPH_ROWS * GRAPH_ROW_LEN, side="right"),
                           np.searchsorted(np.cumsum(entries[a:b]), MOL_ENTRIES, side="right")))
        while (pack_first_fit(tokens[a:b], GRAPH_ROW_LEN, GRAPH_ROWS)[0] < 0).any():
            b = a + max(1, (b - a) * 15 // 16)
        batch = MolBatch(fps.gather(fp_rows[a:b]), np.arange(b - a), None, graphs, graph_rows[a:b])
        buf, dropped = shape.collate(None, [], batch)
        assert dropped == 0
        out.append((buf, b - a))
        a = b
    return out


class TowerChunks(Dataset):
    """Chunks of structures featurised on the fly (nothing cached: these are tens of millions that no
    other run reads) and collated into tower batches (`tower_batches`), in order."""

    def __init__(self, smiles: pl.Series, chunk: int):
        self.smiles, self.chunk, self.shape = smiles, chunk, tower_shape()

    def __len__(self) -> int:
        return -(-len(self.smiles) // self.chunk)

    def __getitem__(self, i: int) -> list[tuple[torch.Tensor, int]]:
        smiles = self.smiles.slice(i * self.chunk, self.chunk).to_list()
        idx, val, lens = _fp_chunk(smiles)
        fps = FingerprintStore(idx, val, np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
        data, _, glens = _graph_chunk(smiles)
        graphs = GraphStore(data, np.concatenate([[0], np.cumsum(glens)]).astype(np.int64))
        rows = np.arange(len(smiles))
        return tower_batches(fps, graphs, rows, rows, self.shape)


@torch.no_grad()
def embed(args: argparse.Namespace) -> None:
    """The window structures (`db.parquet`) and their unit embeddings (`emb.f16`, float16, row-aligned)."""
    started = time.monotonic()
    smiles = pl.read_parquet(args.work / "db.parquet", columns=["smiles"])["smiles"]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("native BF16 CUDA is required")
    device = torch.device("cuda")
    model, _ = load_inverse(args.ckpt, device)
    n, d = len(smiles), model.cfg.d_embed
    print(f"{n} structures to embed", flush=True)
    # Resumable: `emb.done` holds the chunks (of `--chunk` structures) already written. `--redo` (an .npy of
    # chunk indices) rewrites those chunks of a finished file instead.
    path, done_path = args.work / "emb.f16.npy", args.work / "emb.done"
    meta_path, meta = args.work / "emb.json", {"checkpoint_sha256": digest(args.ckpt), "input_sha256": digest(args.work / "db.parquet"), "rows": n, "dimension": d, "chunk": args.chunk}
    done = int(done_path.read_text()) if path.exists() and done_path.exists() else 0
    assert not done or json.loads(meta_path.read_text()) == meta, f"{path} holds another checkpoint's embeddings"
    meta_path.write_text(json.dumps(meta))
    n_chunks = -(-n // args.chunk)
    if not done:
        np.lib.format.open_memmap(path, "w+", np.float16, (n, d))  # the header and the file's size
    todo = np.load(args.redo).tolist() if args.redo is not None else list(range(done, n_chunks))
    assert args.redo is None or done == n_chunks, "--redo repairs a finished file"
    chunks = torch.utils.data.Subset(TowerChunks(smiles, args.chunk), todo)
    shape, dtype = tower_shape(), torch.bfloat16
    # Written with plain positioned writes, not through a memory map: on btrfs, pages changed through a
    # map while they were being written back kept a stale checksum, and 162 blocks of the first file read
    # back as I/O errors.
    header = np.load(path, mmap_mode="r").offset
    fd = os.open(path, os.O_WRONLY)

    @torch.compile(dynamic=False, fullgraph=True)
    def tower(batch):
        with torch.autocast("cuda", dtype=dtype):
            return model.mol(batch, batch["mol_valid"].shape[0])[0].float()

    # One item a worker in flight: the heaviest structures come last (mass order) and take several tower
    # batches a chunk, 28 MiB each.
    loader = DataLoader(chunks, batch_size=None, shuffle=False, num_workers=args.workers, prefetch_factor=1)
    written, t0 = 0, time.time()
    for k, (i, batches) in enumerate(zip(todo, loader, strict=True)):
        rows = torch.cat([tower(shape.views(buf.to(device, non_blocking=True)))[:c] for buf, c in batches])
        assert len(rows) == min(args.chunk, n - i * args.chunk)
        raw = memoryview(rows.half().cpu().numpy().tobytes())
        written_bytes = 0
        while written_bytes < len(raw):
            count = os.pwrite(fd, raw[written_bytes:], header + i * args.chunk * d * 2 + written_bytes)
            if count <= 0:
                raise OSError('embedding positioned write made no progress')
            written_bytes += count
        written += len(rows)
        session_finished = args.session_minutes > 0 and time.monotonic() - started >= args.session_minutes * 60
        if k % 400 == 0 or session_finished:
            os.fsync(fd)
            if args.redo is None:
                atomic_text(done_path, str(i + 1))
            print(f"{written} of {len(todo)} chunks' structures embedded, {written / (time.time() - t0):.0f} structures/s", flush=True)
        if session_finished:
            os.close(fd)
            print(f"embedding session checkpointed at chunk {i + 1}/{n_chunks}", flush=True)
            return
    os.fsync(fd)
    os.close(fd)
    if args.redo is None:
        atomic_text(done_path, str(n_chunks))
    print(f"embedded {written} structures in {time.time() - t0:.0f} s", flush=True)


def atomic_text(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(value)
    temporary.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--chunk', type=int, default=4096)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--redo', type=Path)
    ap.add_argument('--session-minutes', type=float, default=25)
    args = ap.parse_args()
    embed(args)


if __name__ == '__main__':
    main()
