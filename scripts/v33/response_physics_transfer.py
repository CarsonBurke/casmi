"""Run the frozen physical arm on the development Direct adapter, without its judge."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from casmi.eval.replay import require
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.v33 import response_physics as physics
from scripts.v33 import response_physics_inputs as source
from scripts.v33 import response_transfer_inputs as transfer
from scripts.v33.blind_split import FORWARD, _sha

ROOT = Path("data/tmp/v34_physics_transfer_20261211")
TRANSFER = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
TRAINING = "8472ea66bd84962fc88bfa16b485270fb37f37b0f62ad30c49810070eb83549f"


@dataclass(frozen=True)
class Plan:
    ids: np.ndarray
    rows: np.ndarray
    slots: np.ndarray

    def obs_slots(self, off, packed):
        """For each original vote and column, preserve the local measured-peak ordinal."""
        lengths = np.diff(off)
        require((np.diff(packed)[self.slots // 2] == lengths[:, None]).all(), "wrong scan length")
        owner = np.repeat(np.arange(len(lengths)), lengths)
        dest = self.slots[owner]
        indices = packed[dest // 2] + (np.arange(len(owner)) - off[owner])[:, None]
        return indices, dest % 2


def plan(ids, rows):
    """Pack a graph once per scan, padding odd widths to the scorer's two columns."""
    require(ids.ndim == 1 and rows.shape == (len(ids), 2) and len(ids) > 0, "bad vote roster")
    keys = np.stack((np.repeat(ids, 2), rows.ravel()), axis=1)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    scans, counts = np.unique(unique[:, 0], return_counts=True)
    pad = counts % 2
    compact_ids = np.repeat(scans, (counts + pad) // 2)
    positions = np.arange(len(unique)) + np.repeat(pad.cumsum() - pad, counts)
    compact_rows = np.full(2 * len(compact_ids), -1, np.int64)
    compact_rows[positions] = unique[:, 1]
    tail = positions[counts.cumsum() - 1][pad == 1]
    compact_rows[tail + 1] = compact_rows[tail]
    slots = positions[inverse].reshape(-1, 2)
    require((compact_rows >= 0).all() and np.array_equal(compact_rows[slots], rows), "changed candidate")
    require((compact_ids[slots // 2] == ids[:, None]).all(), "changed acquisition")
    return Plan(compact_ids, compact_rows.reshape(-1, 2), slots)


def inputs():
    path = physics.ROOT / "receipt.json"
    require(_sha(path) == TRAINING, "unexpected training physics")
    receipt = json.loads(path.read_bytes())
    require(receipt["response"] == source.RECEIPT == transfer.TRAINING, "changed training projection")
    for code in (physics, source, physics.joint, physics.async_pack, physics.instance_packing):
        p = Path(code.__file__)
        require(_sha(p) == receipt["sources"][p.name], f"changed scorer {p.name}")
    cfg = FORWARD.with_name("config.json")
    require(
        _sha(FORWARD) == receipt["inputs"]["checkpoint"] and _sha(cfg) == receipt["inputs"]["config"],
        "FoldA weights or config drift",
    )
    data, sp = transfer.load(TRANSFER)
    ms = MolStore(mol_cache())
    require(ms.root.name == receipt["inputs"]["store"] and not ms.computed, "wrong molecular cache")
    p = plan(data["scan_ids"], data["rows"])
    peaks = source.observations(sp, p.ids)
    dest = p.obs_slots(data["off"], peaks.off)
    require(len(data["scan_ids"]) == 9212 and len(data["q"]) == 355434, "wrong export size")
    for column in (0, 1):
        require(np.array_equal(peaks.context[dest[0][:, column]], data["q"]), "observation order drift")
    return p, sp, ms, peaks, dest


def main():
    require(not ROOT.exists() or not any(ROOT.iterdir()), "transfer physics already present")
    torch.set_num_threads(1)
    start = time.monotonic()
    with Scope() as scope:
        p, sp, ms, peaks, dest = inputs()
        device = torch.device("cuda")
        model = physics.load_forward_checkpoint(FORWARD, device).eval().requires_grad_(False)
        loaded = time.monotonic()
        observed, global_scores = physics.score_queries(model, ms, sp, p.ids, p.rows, peaks, device)
        scores = global_scores[p.slots // 2, p.slots % 2]
        obs = observed[dest]
        end = time.monotonic()
    metadata = dict(
        schema="casmi.v34.physics-transfer.v1",
        training=TRAINING,
        response=TRANSFER,
        transfer=TRANSFER,
        obs_channels=physics.OBS_CHANNELS,
        global_channels=physics.GLOBAL_CHANNELS,
        candidate_order="Ordered candidate columns of transfer rows.npy",
        scans=len(scores),
        observed=len(obs),
        n_forward_instances=int(p.rows.size),
        distinct=int(np.unique(p.slots).size),
        allow_promotion=False,
        adapter=_sha(Path(__file__)),
        run=dict(
            load_s=loaded - start,
            score_s=end - loaded,
            peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            usage=process(),
            scope=scope.report(),
        ),
    )
    receipt = physics.publish(ROOT, {"obs": obs, "global": scores}, metadata)
    print(json.dumps(dict(receipt=receipt, run=metadata["run"], path=str(ROOT))), flush=True)


if __name__ == "__main__":
    main()
