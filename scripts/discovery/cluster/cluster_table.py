"""Bound register and tape allocations by a signed per-molecule cost class."""

import numpy as np
import torch

from casmi.eval.transfer import checked
from casmi.inverse import cluster_cuda
from scripts.discovery import cluster_release as release
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "45df6ea1ffa421aabe99dc5f02e241870345a19683b7628e0138d6514a382891"
LIMITS = {24: (16, 264), 32: (18, 336), 48: (20, 480), 64: (32, 768), 96: (64, 896), 112: (64, 1536)}
ROOT = release.build.ROOT


class Table:
    def __init__(self, role, graph):
        doc = read_receipt(ROOT / "release.json", PIN)
        require(doc["binding"] == release.binding(), "different compiler")
        meta = doc["records"][role]
        data = release.build.order.load(role)
        self.skip = meta["skip"]
        require(self.skip == data.position[data.width > 3].tolist(), "wrong exceptions")
        self.graph = graph
        self.pos = torch.as_tensor(data.position.copy(), device="cuda", dtype=torch.long)
        self.code = torch.empty(sum(sum(b["ops"]) for b in meta["blocks"]), dtype=torch.long, device="cuda")
        ranges = []
        costs = []
        start = 0
        for j, b in enumerate(meta["blocks"]):
            path = ROOT / f"{role}_{j * release.build.BLOCK}.npz"
            with np.load(checked(path, b["pin"]), allow_pickle=False) as z:
                code = z["code"].view(np.int64)
                self.code[start : start + len(code)].copy_(torch.from_numpy(code))
                off = z["offsets"] + start
                ranges.append(np.stack((off[:-1], off[1:]), 1))
                costs.append(z["stats"])
                start += len(code)
        stats = np.concatenate(costs)
        require(
            start == len(self.code) and np.array_equal(stats[:, 0], np.diff(data.atom_off)),
            "wrong dimensions",
        )
        self.ranges = torch.as_tensor(np.concatenate(ranges), device="cuda")
        capacity = np.zeros(len(stats), np.int32)
        for width, (slots, saved) in reversed(LIMITS.items()):
            capacity[(stats[:, 0] <= width) & (stats[:, 3] <= slots) & (stats[:, 4] <= saved)] = width
        require(bool(capacity.all()), "uncovered program")
        self.width = torch.as_tensor(capacity, device="cuda")
        require(
            torch.equal(graph.lengths(self.pos), torch.as_tensor(stats[:, 0].copy(), device="cuda")),
            "wrong graph",
        )

    def rows(self, pos):
        idx = torch.searchsorted(self.pos, pos.contiguous()).clamp_max(len(self.pos) - 1)
        torch._assert_async((self.pos[idx] == pos).all(), "unsupported position")
        return idx

    def lengths(self, pos):
        return self.width[self.rows(pos)]

    def gather(self, pos, width):
        return self.graph.gather(pos, width)

    def schedule(self, pos, width, modes=3):
        idx = self.rows(pos)
        torch._assert_async((self.width[idx] <= width).all(), "program overflow")
        return cluster_cuda.Schedule(self.code, self.ranges[idx].repeat_interleave(modes, 0), *LIMITS[width])
