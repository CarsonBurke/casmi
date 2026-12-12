"""Recheck published likelihoods and scan–graph reuse, without labels or model forwards."""

from __future__ import annotations

import json

import numpy as np

from casmi.eval.replay import require
from casmi.usage import process
from scripts.v33 import response_physics_transfer as adapter
from scripts.v33.blind_split import _sha

TRANSFER_PHYSICS = "8e8652b29982bac24e0511f31ff5a4c8c1a9753d97771979dc1d526901708672"


def check_output(root, expected, off):
    require(_sha(root / "receipt.json") == expected, "unrecognized physical receipt")
    receipt = json.loads((root / "receipt.json").read_bytes())
    require(tuple(receipt["obs_channels"]) == adapter.physics.OBS_CHANNELS, "changed observed channels")
    require(tuple(receipt["global_channels"]) == adapter.physics.GLOBAL_CHANNELS, "changed global channels")
    require(set(receipt["files"]) == {"obs.npy", "global.npy"}, "missing physical output")
    for name, sha in receipt["files"].items():
        require(_sha(root / name) == sha, f"changed {name}")
    obs = np.load(root / "obs.npy", mmap_mode="r")
    g = np.load(root / "global.npy", mmap_mode="r")
    require(obs.dtype == g.dtype == np.float32 and obs.shape == (off[-1], 2, 16), "bad local array")
    require(g.shape == (len(off) - 1, 2, 4) and np.isfinite(g).all(), "bad global array")
    for lo in range(0, len(g), 1024):
        hi = min(lo + 1024, len(g))
        batch = obs[off[lo] : off[hi]]
        require(np.isfinite(batch).all(), "nonfinite physical features")
        require(np.array_equal(batch[:, :, 6], batch[:, :, 4] == 0), "missing indicator mismatch")
        repeat = np.repeat(g[lo:hi, :, :2], np.diff(off[lo : hi + 1]), axis=0)
        require(np.array_equal(batch[:, :, -2:], repeat[:, :, ::-1]), "misaligned global likelihoods")
    return obs, g


def check_repeated(ids, rows, off, obs, g):
    keys = np.stack((np.repeat(ids, 2), rows.ravel()), 1)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    canonical = first[inverse].reshape(-1, 2)
    require(np.array_equal(g, g[canonical // 2, canonical % 2]), "repeated scan–graph likelihoods differ")
    owner = np.repeat(np.arange(len(ids)), np.diff(off))
    local = np.arange(len(obs)) - off[owner]
    for col in (0, 1):
        source = canonical[owner, col]
        index = off[source // 2] + local
        require(np.array_equal(obs[:, col], obs[index, source % 2]), "repeated physical features differ")
    return len(keys) - len(first)


def main():
    off = np.load(adapter.source.RESPONSE / "off.npy")
    check_output(adapter.physics.ROOT, adapter.TRAINING, off)
    data, _ = adapter.transfer.load(adapter.TRANSFER)
    obs, g = check_output(adapter.ROOT, TRANSFER_PHYSICS, data["off"])
    duplicates = check_repeated(data["scan_ids"], data["rows"], data["off"], obs, g)
    print(dict(training=int(off[-1]), transfer=len(obs), duplicate_slots=duplicates, usage=process()))


if __name__ == "__main__":
    main()
