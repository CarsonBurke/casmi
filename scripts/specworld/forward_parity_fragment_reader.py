"""Score frozen Forward-v4.0 through Arm A's native collation on the locked W1 lane, for exact parity.

A residual reader on a frozen Forward-v4.0 anchor needs Forward's per-acquisition log-likelihood for every banked
candidate. Arm A's banks collate through `RaggedCollator` with the bank's own peak features, and Forward-v4.0's
served scores came from sealed path-ion tapes with a separate native14 sidecar. This job scores W1's
(candidate, acquisition) terms through Arm A's path, so the paired read can compare them with the archived
`forward_v4` column before any fit trusts the path. Exact-repair drawings (status 1) are scored as their native
records, as Forward-v4.0 saw them.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from casmi import receipt, usage
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import training_device
from scripts.forward_v3.score import LikelihoodTile
from scripts.specworld.physics_data import FORWARD_CHECKPOINT
from scripts.specworld.score_fragment_reader import (
    PLAN_FORMAT,
    V6_REPORT,
    ScoringTiles,
    _json,
    _release,
    score_lane,
)

CHECKPOINT = Path("runs/forward/v4-cascade-normuon/ema_fixed.pt")
HITS = 20


class ForwardTiles(ScoringTiles):
    """Arm A's held tiles, scored by Forward-v4.0's native per-acquisition likelihood."""

    annotated = False

    def _runner(self, shape):
        if shape not in self.runners:
            tile = LikelihoodTile(self.model, shape.raw, HITS).eval()

            body = compile_static(tile, variants=1, fullgraph=True)

            def forward(v):
                ll, _, _, edge_overflow, hit_overflow = body(v)
                return ll, edge_overflow + hit_overflow

            self.runners[shape] = GraphedForward(tile, forward, StaticBatch(shape, self.device), torch.bfloat16)
        return self.runners[shape]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-peaks", type=int, help="re-pack each acquisition's strongest peaks, as served")
    args = parser.parse_args()
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("Forward parity scoring requires mlq and gpuscope")
    args.out.mkdir(parents=True, exist_ok=False)
    prep = _json(args.prepared / "manifest.json")
    if prep["format"] != PLAN_FORMAT:
        raise ValueError("expected the sealed quarter held plan")
    current, stamp = _release(check_unsealed(Path(prep["v6_path"])), "casmi-specworld-physics-v6-held", V6_REPORT)
    if stamp != prep["v6"]:
        raise ValueError("the held plan used a different comparator release")
    checkpoint = receipt.file_digest(CHECKPOINT)
    if checkpoint["sha256"] != FORWARD_CHECKPOINT:
        raise ValueError("not the served Forward-v4.0 checkpoint")
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    device = training_device()
    net = ForwardModel(ForwardConfig(**saved["config"]["model"])).to(device).eval()
    net.load_state_dict(saved["weights"], strict=True)
    runner = ForwardTiles(net, device)
    with usage.Scope() as scope, torch.no_grad():
        started = time.monotonic()
        digest, timing = score_lane(Path("data"), current, args.prepared / "w1", "w1", prep["lanes"]["w1"],
                                    runner, args.out / "w1-scans.parquet", native_repairs=True,
                                    max_peaks=args.max_peaks)
        timing["wall_s"] = time.monotonic() - started
    receipt.write(args.out / "report.json", {"checkpoint": checkpoint, "prepared": receipt.file_digest(
        args.prepared / "manifest.json"), "max_peaks": args.max_peaks, "w1": digest, "timing": timing, "usage": scope.report()})
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
