"""Paired frozen Forward timing with a live, nonzero learned bridge and dropout."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from casmi.usage import process  # noqa: E402
from casmi.v33.frozen_grid import FrozenGrid  # noqa: E402
from scripts.v33 import profile_live as p  # noqa: E402
from scripts.v33.profile_ion_match import _process_mib, _smi  # noqa: E402


class AuditGrid(FrozenGrid):
    """Profile-only independent copy held until the first readback."""

    snapshot = None

    def insert(self, grid, absent):
        super().insert(grid, absent)
        self.snapshot = {k: t.detach().cpu().clone() for k, t in grid.items()}

    def lookup(self, *args):
        pair = super().lookup(*args)
        if pair is not None and self.snapshot is not None:
            grid, _ = pair
            if self.snapshot.keys() != grid.keys() or not all(
                torch.equal(t.contiguous().view(torch.int32), grid[k].cpu().contiguous().view(torch.int32))
                for k, t in self.snapshot.items()
            ):
                raise RuntimeError("Lossy cache codec")
            self.snapshot = None
        return pair


def measure(device, *, training_shapes=False):
    cpu = device.type == "cpu"
    if not cpu:
        free = int(_smi("--query-gpu=memory.free"))
        if free < (8100 if training_shapes else 4352):
            raise RuntimeError("Insufficient desktop reserve")
        torch.empty(1, device=device)
        budget = (7168 if training_shapes else 2400) - _process_mib() - 384
        if budget < 900:
            raise RuntimeError("Insufficient allocator budget")
        torch.cuda.set_per_process_memory_fraction(
            budget * 1024**2 / torch.cuda.get_device_properties(0).total_memory
        )
        p._emit("cap", mib=budget, free=free)
    torch.set_num_threads(1)
    torch.manual_seed(3407)
    assert p._sha256(p.FWD) == "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"
    assert p._sha256(p._shard(True)) == "2fd4528a5e63691895f5f9a9a0f03da2942d3059ed5187892a24f68ab734d02d"
    fwd = p.load_forward_checkpoint(p.FWD, device)
    ms = p.Heavy3CutMolStore(p.mol_cache(p.SHARED / "data/cache"), persistent=True)
    pc = p.live.BilateralPairformerConfig(frag_post_dim=32, prior_clear_col_indices=tuple(range(1, 12)))
    jc = p.live.JointForwardPairformerConfig(
        freeze_forward=True, k_total=4 if cpu else 128, k_grad=2 if cpu else 32
    )
    model = p.live.JointForwardPairformerV33(fwd, pc, jc).to(device)
    torch.nn.init.normal_(model.pairformer.head_out.weight, std=0.1)
    torch.nn.init.normal_(model.pairformer.stream_b.ctx_fc2.weight, std=0.1)
    totals = dict(A=0.0, B=0.0, fill=0.0)
    stats = {}
    count = 0
    requested = 2 if cpu else (12 if training_shapes else 6)
    slots = 131072 if training_shapes else 32768
    overlaps = {"A": [], "B": []}

    def source():
        if cpu:
            yield from p._cases(pc, jc, ms, training=True, small=True)
        else:
            sp = p.load_packed_spectra(p.DATA / "pretrain_25k/spectra")
            for i, bag in enumerate(p.load_joint_bags(p._shard(True))):
                if len(bag.cand_mc_rows) != 128 or len(bag.scan_ids) > (4 if training_shapes else 2):
                    continue
                pack = p.prepack_joint_batch_host([bag], ms, sp, jc, pc, training=True, batch_seed=110)
                shape = pack.host_all.shape
                if shape.pairs <= slots and shape.chunks * shape.chunk_len <= slots:
                    yield i, sp, [bag], pack

    for index, sp, bags, pack in source():
        p._emit(
            "case", position=index, K=jc.k_total, n=len(bags[0].scan_ids), pairs=pack.host_all.shape.pairs
        )
        cache = AuditGrid(model, ms, sp, p.SHARED / "data/tmp/v33_frozen_20261211")

        def step(mode, cache=cache, bags=bags, sp=sp, pack=pack):
            model.frozen_grid = None if mode == "A" else cache
            t, peak, fields = p._score(model, bags, sp, ms, pack, True, device)
            if mode in totals:
                totals[mode] += t
            return fields, t, peak

        if not count:
            step("A")
            totals["A"] = 0.0
        original, _, _ = step("fill")
        copy, _, _ = step("readback")
        codec = p._compare(original, copy)
        p._emit("codec", **codec)
        if (
            cache.snapshot is not None
            or max(codec["max_abs_delta"].values()) > 0.0001
            or codec["gradient_cosine"] < 0.99999
        ):
            raise RuntimeError("Fill and its readback differ")
        del original, copy
        with torch.no_grad():
            model.frag_post_proj[1].weight.mul_(1.01)
        base = previous = None
        for arm in "ABBA":
            fields, t, peak = step(arm)
            if base is None:
                base = fields
            delta = p._compare(base, fields)
            p._emit("read", arm=arm, s=t, peak=peak, **delta)
            if fields is not base:
                overlaps[arm].append(delta["ranks"]["ll_total"]["top25_overlap"])
            if arm == "B":
                if previous is not None:
                    repeat = p._compare(previous, fields)
                    p._emit("repeated_hit", **repeat)
                    if repeat["gradient_cosine"] < 0.99999 or max(repeat["max_abs_delta"].values()) > 0.0001:
                        raise RuntimeError("Adapted scorer not repeatable")
                previous = fields
        assert cache.hits == 3
        for k, v in cache.stats().items():
            stats[k] = stats.get(k, 0) + v
        cache.close()
        count += 1
        if count == requested:
            break
    if count != requested:
        raise ValueError("Insufficient representative questions")
    means = {k: sum(v) / len(v) for k, v in overlaps.items()}
    p._emit(
        "result",
        overlap=means,
        n=count,
        stats=stats,
        t=totals,
        speed=totals["A"] / totals["B"],
        amortized=2.5 * totals["A"] / (totals["fill"] + 2 * totals["B"]),
        usage=process(),
        process_mib=None if cpu else _process_mib(),
    )

    if training_shapes and (
        means["B"] < 0.99
        or totals["A"] < 1.2 * totals["B"]
        or 2.5 * totals["A"] <= totals["fill"] + 2 * totals["B"]
    ):
        raise RuntimeError("Inadequate stability or throughput on frozen training inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--training-shapes", action="store_true")
    args = parser.parse_args()
    measure(torch.device(args.device), training_shapes=args.training_shapes)
