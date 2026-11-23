"""A per-epoch proof of what a training run was fed: the sampler's batch plans and the prepared batches' bytes.

Replaces replaying a run from staged copies of its batches (tag `inverse-staged-replay`): a run of the same code,
data and config reproduces both digests of every epoch, and a run fed anything else, in any order, does not. Two
digests per epoch, kept apart so a mismatch says where inputs diverged:

- `index`: on the host, blake2b (32 bytes) chained over the trained batches in order, each link the previous digest
  and the batch's `plan_key` (its epoch, index and the sampler's index arrays: structures, spectra, candidate
  sources, rows, slots, dropped peaks; a list objective's plan, `casmi.inverse.lists.ListBatches.plan_key`, keyed in
  its loader worker). It changes with any sampling decision, before collation.
- `content`: on the device, a Horner chain (from `SEED`, `acc * FOLD + checksum`, mod 2**64) of each prepared batch's
  `checksum`: its buffer (the flat batch the step graph reads, `casmi.cuda_graph.StaticBatch.buf`) as int32 words,
  each times a fixed odd weight of its position, summed mod 2**64. A changed word moves its batch's checksum by
  weight * delta, never 0 mod 2**64 for an odd weight; the position weights make it see swapped words; the chain
  makes it see swapped or skipped batches. Integer sums are exact and order-free, so it is deterministic on any
  device and under any reduction order. Nothing reads it back until the epoch closes: one host sync per epoch.

Cost per step (S1-A shape): `content` is one fused read of the 64 MiB batch, estimated at 40-50 us of a 185 ms step
(0.03%) from the card's ~1.5 TB/s; `index` hashes the plan's ~0.1 MB on the host, which plans the next batch while the
step runs (measured 0.09 ms of host time on this machine, 0.05% of the step).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from casmi.cuda_graph import compiled

INDEX_BYTES = 32
FOLD = -0x61C8864680B583EB  # 0x9E3779B97F4A7C15 as int64: odd and = 5 mod 8, so it has the full order 2**62
SEED = 1  # the content chain's start: nonzero, so leading all-zero batches still move it (FOLD**n differs per n)


def _wrap(value: int) -> int:
    """An unsigned 64-bit constant as the int64 of the same bits."""
    return (value + 2**63) % 2**64 - 2**63


_MIX = (_wrap(0x9E3779B97F4A7C15), _wrap(0xBF58476D1CE4E5B9), _wrap(0x94D049BB133111EB))


def plan_key(epoch: int, index: int, arrays: Iterable[np.ndarray | None]) -> bytes:
    """One batch's sampling decisions: its epoch, its index in the epoch and its plan's arrays (dtype, shape, bytes;
    None for an absent one)."""
    h = hashlib.blake2b(digest_size=INDEX_BYTES)
    h.update(np.array([epoch, index], np.int64).tobytes())
    for a in arrays:
        if a is None:
            h.update(b"-")
            continue
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.data)
    return h.digest()


def chain(previous: bytes, key: bytes) -> bytes:
    return hashlib.blake2b(previous + key, digest_size=INDEX_BYTES).digest()


def words(buf: torch.Tensor) -> torch.Tensor:
    """A flat uint8 batch buffer as the int32 words `checksum` reads (bytes widened when its length is no multiple of
    4)."""
    flat = buf.reshape(-1)
    return flat.view(torch.int32) if flat.numel() % 4 == 0 and flat.data_ptr() % 4 == 0 else flat.to(torch.int32)


def mix_constants(device: torch.device | str) -> torch.Tensor:
    """`_MIX` as an int64 tensor on `device`. Compiled, the hash must read its constants as a tensor: Inductor treats
    `(arange + 1) * c` as an index expression, folds it with Python's unbounded integers, and emits a literal outside
    int64 (Triton: "Nonrepresentable integer", job 23280). Loaded from a tensor, the products wrap mod 2**64 as in
    eager."""
    return torch.tensor(_MIX, dtype=torch.int64, device=device)


def checksum(w: torch.Tensor, mix: torch.Tensor | None = None) -> torch.Tensor:
    """sum_i weight(i) * w[i] mod 2**64 (int64, on w's device), weight(i) an odd splitmix64-like hash of i. `mix`:
    `mix_constants(w.device)`, made once by a caller that folds every batch."""
    m = mix_constants(w.device) if mix is None else mix
    z = (torch.arange(w.numel(), device=w.device, dtype=torch.int64) + 1) * m[0]
    z = (z ^ (z >> 30)) * m[1]
    z = (z ^ (z >> 27)) * m[2]
    return (((z ^ (z >> 31)) | 1) * w.to(torch.int64)).sum()


def fold(acc: torch.Tensor, w: torch.Tensor, mix: torch.Tensor | None = None) -> torch.Tensor:
    return acc * FOLD + checksum(w, mix)


def _fold_on(device: torch.device):
    """`fold` as one fused Inductor reduction on a GPU (no position-weight tensor, no widened copy of the batch:
    one read of it); eager elsewhere. Both give the same integers. A region of its own per digest: a digest observes
    one batch buffer (the run's StaticBatch): its one shape, declared as any StaticBatch-fed region (2)."""
    if device.type != "cuda":
        return fold
    return compiled(fold, variants=2, fullgraph=True)


class InputDigest:
    """The running digests of the current epoch (`observe` each prepared batch on the device, `index` its plan on the
    host, `close` at the epoch's end). `state` and `load` carry an unfinished epoch across a resume."""

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        self._fold = _fold_on(self.device)
        self._mix = mix_constants(self.device)
        self.reset()

    def reset(self, first: int = 0) -> None:
        self.chain = bytes(INDEX_BYTES)
        self.content = torch.full((), SEED, dtype=torch.int64, device=self.device)
        self.first, self.batches = first, 0

    def observe(self, buf: torch.Tensor) -> None:
        """Fold a prepared batch buffer in (queued on the current stream after whatever wrote it; no sync)."""
        self.content = self._fold(self.content, words(buf), self._mix)

    def index(self, key: bytes) -> None:
        self.chain = chain(self.chain, key)
        self.batches += 1

    def state(self) -> dict:
        """The running digests, read back (a sync), for a checkpoint."""
        return {"index": self.chain.hex(), "content": int(self.content.item()), "first": self.first,
                "batches": self.batches}

    def load(self, state: dict | None, in_epoch: int) -> None:
        """Continue a checkpoint's epoch at `in_epoch`; without its state (an older checkpoint) the digests restart
        there, and `first` > 0 marks the epoch's record as partial."""
        if state is None or state["first"] + state["batches"] != in_epoch:
            self.reset(first=in_epoch)
            return
        self.chain = bytes.fromhex(state["index"])
        self.content = torch.tensor(state["content"], dtype=torch.int64, device=self.device)
        self.first, self.batches = state["first"], state["batches"]

    def close(self, epoch: int, last_step: int) -> dict:
        """The epoch's record (one sync), and a fresh chain for the next."""
        record = {"epoch": epoch, "first_index": self.first, "batches": self.batches, "last_step": last_step,
                  "index_blake2b": self.chain.hex(), "content_fold": f"{int(self.content.item()) % 2**64:016x}"}
        self.reset()
        return record


def read_records(path) -> dict[int, dict]:
    """A run's epoch records (`inputs.jsonl`) by epoch, the most complete (lowest `first_index`) of each. A resumed
    run may write an epoch twice: whole both times (it closed, then the session ended before its checkpoint), when
    the copies must agree; or once whole and once partial (resumed mid-epoch without the digest state, or a run
    ended mid-epoch at its step total and later extended), when the whole one stands."""
    out: dict[int, dict] = {}
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        epoch = record["epoch"]
        fields = {k: v for k, v in record.items() if k != "attempt"}
        held = out.get(epoch)
        if held is not None and held["first_index"] == fields["first_index"] and held != fields:
            raise ValueError(f"{path}: epoch {epoch} recorded twice with different inputs")
        if held is None or fields["first_index"] < held["first_index"]:
            out[epoch] = fields
    return out


def compare(reference, replay) -> list[str]:
    """The epochs whose inputs differ between two runs' `inputs.jsonl` (each epoch both recorded in whole), as
    messages; empty when the replay was fed exactly the reference's batches."""
    a, b = read_records(reference), read_records(replay)
    out = []
    for epoch in sorted(a.keys() & b.keys()):
        x, y = a[epoch], b[epoch]
        if x["first_index"] or y["first_index"]:
            out.append(f"epoch {epoch}: a partial record (resumed without its digest state) proves nothing")
        elif x != y:
            what = [k for k in sorted(x.keys() | y.keys()) if x.get(k) != y.get(k)]
            out.append(f"epoch {epoch}: differs in {', '.join(what)}")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Check that a replay was fed the reference run's inputs, epoch by epoch.")
    p.add_argument("reference", type=Path, help="the reference run's inputs.jsonl")
    p.add_argument("replay", type=Path, help="the replay's inputs.jsonl")
    a = p.parse_args(argv)
    common = sorted(read_records(a.reference).keys() & read_records(a.replay).keys())
    if not common:
        raise SystemExit("no epoch was recorded by both runs")
    if problems := compare(a.reference, a.replay):
        raise SystemExit("\n".join(problems))
    print(f"inputs identical over epochs {common}")


if __name__ == "__main__":
    main()
