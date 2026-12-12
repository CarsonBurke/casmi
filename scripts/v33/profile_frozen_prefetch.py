"""Measure repeated K128 host packing independently of the GPU and of training."""

from __future__ import annotations

import argparse
import hashlib
import resource
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from casmi.usage import process  # noqa: E402
from casmi.v33.async_pack import AsyncJointBatchPrefetcher, prepare_joint_inputs  # noqa: E402
from casmi.v33.frozen_grid import FrozenGrid, _slate  # noqa: E402
from scripts.v33 import profile_live as p  # noqa: E402


class _JudgeOnly(AsyncJointBatchPrefetcher):
    """Time the independent CPU work left if every frozen slate could be replayed."""

    def _pack_one(self, idx):
        inputs = prepare_joint_inputs(
            self._batches[idx],
            self._spectra,
            self._joint_cfg,
            self._pairformer_cfg,
            training=True,
            batch_seed=self._batch_seeds[idx],
        )
        inputs.host_all = None  # Preserve the async marker used in the physical key.
        return inputs


def _io():
    return next(
        int(s.split()[1])
        for s in Path("/proc/self/io").read_text().splitlines()
        if s.startswith("read_bytes:")
    )


def _faults():
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


def _run(stream, ms, sp, delay, *, model=None, checksum=False):
    waits, sizes = [], []
    h = hashlib.sha256()
    read, faults, cpu = _io(), _faults(), process()["cpu_s"]
    start = t = time.perf_counter()
    with stream:
        for bags, pack in stream:
            waits.append(1e3 * (time.perf_counter() - t))
            assert bags[0] is pack.eff_bags[0]
            h.update(_slate(pack, ms, sp))
            sizes.append(getattr(pack, "nbytes", 0))
            if model is not None:
                pack.validate(bags, ms, sp, model.joint_cfg, model.pairformer.cfg, True)
                grid, absent = model.frozen_grid.lookup(model, pack, ms, sp, model._device())
                if checksum:
                    for key in sorted(grid):
                        h.update(grid[key].contiguous().numpy())
                    h.update(repr(absent).encode())
                del grid, absent
            if delay:
                time.sleep(delay)
            t = time.perf_counter()
    n = len(waits)
    return dict(
        n=n,
        wall_ms=1e3 * (time.perf_counter() - start) / n,
        cpu_ms=1e3 * (process()["cpu_s"] - cpu) / n,
        wait_ms=np.mean(waits),
        p95_wait_ms=np.percentile(waits, 95),
        max_host_bytes=max(sizes),
        read_bytes=_io() - read,
        faults=_faults() - faults,
        sha=h.hexdigest(),
    )


def measure(*, replay: bool):
    torch.set_num_threads(1)
    assert p._sha256(p._shard(True)) == "2fd4528a5e63691895f5f9a9a0f03da2942d3059ed5187892a24f68ab734d02d"
    ms = p.Heavy3CutMolStore(p.mol_cache(p.SHARED / "data/cache"), persistent=True)
    sp = p.load_packed_spectra(p.DATA / "pretrain_25k/spectra")
    pc = p.live.BilateralPairformerConfig(frag_post_dim=32, prior_clear_col_indices=tuple(range(1, 12)))
    jc = p.live.JointForwardPairformerConfig(freeze_forward=True, k_total=128, k_grad=32)
    rows = p.load_joint_bags(p._shard(True))
    if replay:
        _replay(ms, sp, pc, jc, rows)
        p._emit("usage", **process())
        return
    idxs = [i for i, b in enumerate(rows) if len(b.cand_mc_rows) == 128 and 1 <= len(b.scan_ids) <= 4][:32]
    batches = [[rows[i]] for i in idxs]
    assert len(batches) == 32
    p._emit("cases", slots=idxs, scans=[len(b.scan_ids) for (b,) in batches])
    sha = None
    for order, delay in (("WABBA", 0), ("BAAB", 0.032)):
        for arm in order:
            cls = _JudgeOnly if arm == "B" else AsyncJointBatchPrefetcher
            stream = cls(batches, ms, sp, jc, pc, training=True, num_workers=2, prefetch_depth=2, seed=110)
            fields = _run(stream, ms, sp, delay)
            sha = sha or fields["sha"]
            assert fields["sha"] == sha
            p._emit("host", arm=arm, delay=delay, **fields)
    p._emit("usage", **process())


@torch.no_grad()
def _replay(ms, sp, pc, jc, rows):
    assert p._sha256(p.FWD) == "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"
    torch.manual_seed(3407)
    device = torch.device("cpu")
    fwd = p.load_forward_checkpoint(p.FWD, device)
    model = p.live.JointForwardPairformerV33(fwd, pc, jc).train()
    with closing(FrozenGrid(model, ms, sp, p.SHARED / "data/tmp/v33_frozen_20261211")) as cache:
        model.frozen_grid = cache
        reader = cache.reader(device, 2)
        batches = []
        for i, bag in enumerate(rows):
            if len(bag.cand_mc_rows) != 128 or not 1 <= len(bag.scan_ids) <= 2:
                continue
            pack = p.prepack_joint_batch_host([bag], ms, sp, jc, pc, training=True, batch_seed=110)
            shape = pack.molecules().shape
            if max(shape.pairs, shape.chunks * shape.chunk_len) > 65_536:
                continue
            model([bag], ms, sp, prepacked_all=pack)
            p._emit("fill", position=i, scans=len(bag.scan_ids), pairs=shape.pairs, **cache.stats())
            batches.append([bag])
            if len(batches) == 3:
                break
        assert len(batches) == 3
        del pack
        for order, delay, check in (("AB", 0, True), ("ABBA", 0, False), ("BAAB", 0.032, False)):
            sha = None
            for arm in order:
                staged = arm == "B"
                stream = AsyncJointBatchPrefetcher(
                    batches * (1 if check else 4),
                    ms,
                    sp,
                    jc,
                    pc,
                    training=True,
                    num_workers=2,
                    prefetch_depth=2,
                    seed=110,
                    frozen_reader=reader if staged else None,
                )
                before = cache.prefetched
                fields = _run(stream, ms, sp, delay, model=model, checksum=check)
                assert cache.prefetched - before == (len(stream) if staged else 0)
                sha = sha or fields["sha"]
                assert fields["sha"] == sha
                p._emit("check" if check else "replay", arm=arm, delay=delay, **fields)
        p._emit("cache", **cache.stats())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--replay", action="store_true", help="Time full host preparation through CPU grid decode"
    )
    measure(**vars(parser.parse_args()))
