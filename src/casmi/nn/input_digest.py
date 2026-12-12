from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from casmi.nn.cuda_graph import compiled

INDEX_BYTES = 32
FOLD = -0x61C8864680B583EB
SEED = 1


def _wrap(value: int) -> int:
    return (value + 2**63) % 2**64 - 2**63


_MIX = (_wrap(0x9E3779B97F4A7C15), _wrap(0xBF58476D1CE4E5B9), _wrap(0x94D049BB133111EB))


def plan_key(epoch: int, index: int, arrays: Iterable[np.ndarray | None]) -> bytes:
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
    flat = buf.reshape(-1)
    return flat.view(torch.int32) if flat.numel() % 4 == 0 and flat.data_ptr() % 4 == 0 else flat.to(torch.int32)


def mix_constants(device: torch.device | str) -> torch.Tensor:
    return torch.tensor(_MIX, dtype=torch.int64, device=device)


def checksum(w: torch.Tensor, mix: torch.Tensor | None = None) -> torch.Tensor:
    m = mix_constants(w.device) if mix is None else mix
    z = (torch.arange(w.numel(), device=w.device, dtype=torch.int64) + 1) * m[0]
    z = (z ^ (z >> 30)) * m[1]
    z = (z ^ (z >> 27)) * m[2]
    return (((z ^ (z >> 31)) | 1) * w.to(torch.int64)).sum()


def fold(acc: torch.Tensor, w: torch.Tensor, mix: torch.Tensor | None = None) -> torch.Tensor:
    return acc * FOLD + checksum(w, mix)


def _fold_on(device: torch.device):
    if device.type != "cuda":
        return fold
    return compiled(fold, variants=2, fullgraph=True)


class InputDigest:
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
        self.content = self._fold(self.content, words(buf), self._mix)

    def index(self, key: bytes) -> None:
        self.chain = chain(self.chain, key)
        self.batches += 1

    def state(self) -> dict:
        return {"index": self.chain.hex(), "content": int(self.content.item()), "first": self.first,
                "batches": self.batches}

    def load(self, state: dict | None, in_epoch: int) -> None:
        if state is None or state["first"] + state["batches"] != in_epoch:
            self.reset(first=in_epoch)
            return
        self.chain = bytes.fromhex(state["index"])
        self.content = torch.tensor(state["content"], dtype=torch.int64, device=self.device)
        self.first, self.batches = state["first"], state["batches"]

    def close(self, epoch: int, last_step: int) -> dict:
        record = {"epoch": epoch, "first_index": self.first, "batches": self.batches, "last_step": last_step,
                  "index_blake2b": self.chain.hex(), "content_fold": f"{int(self.content.item()) % 2**64:016x}"}
        self.reset()
        return record


def read_records(path) -> dict[int, dict]:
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
