"""Train the uncovered lattice residual against a frozen enumerated likelihood."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled, use_blocking_sync, use_expandable_segments
from casmi.forward.model import ForwardConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.lattice_hybrid import HybridResidualPhysics
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.training import EMA
from scripts.forward_v3.train import SEED, verify_update_counts
from scripts.specworld.lattice_batches import LatticeTape, expand_graph
from scripts.specworld.lattice_capacity import rebucket_replay
from scripts.specworld.lattice_hybrid_tape import V5_SHA, HybridTape
from scripts.specworld.physics_data import REBIND
from scripts.specworld.prepare_lattice_reach import fit_sources, verify_probe_native
from scripts.specworld.prepare_physics_v6 import add_fit_paths
from scripts.specworld.train_lattice_reach import (
    MIN_IMPROVEMENT,
    PATIENCE,
    RANK_SCALE,
    RANK_WEIGHT,
    checked_reachable_endpoint,
    issue_list_tape,
    listwise,
    probe_metrics,
    schedule,
)
from scripts.specworld.train_physics_v6 import CE_WEIGHT, PinnedIngress, page_batches, verify_fit_tiles

FORMAT = "casmi-lattice-hybrid-v8"
LR = 2e-4


class Objective(nn.Module):
    def __init__(self, model, shape, role, average=1.):
        super().__init__()
        self.model, self.shape, self.role, self.average = model, shape, role, average

    def forward(self, batch):
        out = self.model(batch | expand_graph(batch, self.shape))
        score = out["spec_ll"]
        live, truth = batch["inst_valid"], batch["truth_instance"]
        residual = out["residual_ll"]
        if self.role == "positive":
            loss = -residual.sum() / self.average + CE_WEIGHT * out["ce_loss"]
            nll, targets = -score.sum(), live.sum()
        else:
            nll, targets = listwise(score, batch["i_spec"].long(), live, truth, self.shape.scans)
            if self.role == "probe":
                return torch.stack((-score.masked_fill(~truth, 0.).sum(), truth.sum(), nll, targets)).double()
            loss = RANK_WEIGHT * nll / self.average
        return loss, torch.stack((nll.detach(), targets, live.sum(), residual.detach().sum(),
                                  out["signal_tic"].sum())).double()


def tapes_for(args):
    epoch, binding, _ = fit_sources(args)
    base = LatticeTape(args.positive, binding | {"role": "fit"})
    verify_fit_tiles(base, epoch, profile=False)
    rank = issue_list_tape(args.reachable / "rank", binding, "rank")
    probe = issue_list_tape(args.reachable / "probe", binding, "probe-rank")
    _, reference = verify_probe_native(args.data, probe.binding["selection"], base.adducts)
    if reference != probe.binding["native"]:
        raise ValueError("probe acquisition generation changed")
    layouts = {name: rebucket_replay({name: tape})[name]
               for name, tape in (("positive", base), ("rank", rank), ("probe", probe))}
    cut = {"positive": args.reachable / "positive-cut",
           "rank": args.reachable / "rank/cut", "probe": args.reachable / "probe/cut"}
    tapes = {name: HybridTape(tape, cut[name], args.native / name)
             for name, tape in (("positive", base), ("rank", rank), ("probe", probe))}
    if any(tape.adducts != epoch.adducts for tape in tapes.values()):
        raise ValueError("hybrid companion changed acquisition vocabularies")
    return tapes, layouts, rank.binding, binding


def make_model(config):
    return HybridResidualPhysics(ForwardConfig(**config["model"]), n_carriers=config["carriers"])


def choose(best, stale, pass_id, value):
    if not math.isfinite(value):
        raise ValueError("nonfinite plateau probe")
    return (value, pass_id, 0) if value < best - MIN_IMPROVEMENT else (best, None, stale + 1)


def qualified(run, audit):
    result = json.loads(check_unsealed(run / "result.json").read_text())
    if (result["format"] != FORMAT or result["stop"] != "probe_plateau"
            or result["guard"] != receipt.file_digest(audit)):
        raise ValueError("hybrid score requires a plateau-qualified signed fit")
    endpoint = require_digest(check_unsealed(run / "ema_fixed.pt"), result["checkpoint"])
    saved = torch.load(endpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if (config["frozen_v5"] != V5_SHA or config["guard"] != result["guard"]
            or config["positive_scans"] != 1_601_698):
        raise ValueError("hybrid checkpoint changed frozen physics or V4 scope")
    best, best_pass, stale = math.inf, None, 0
    for i, row in enumerate(result["history"], 1):
        positive, rank = row["counts"]
        expected_updates = i * sum(config["tiles"].values())
        read = row["probe"]
        if (row["pass"] != i or positive[1] != config["positive_scans"] or positive[2] != positive[1]
                or rank[1:3] != [config["rank_queries"], config["rank_candidates"]]
                or any(row["updates"][k] != expected_updates for k in ("adamw", "ema"))
                or not math.isclose(read["loss"], read["nll"] + RANK_WEIGHT * read["rank_ce"])):
            raise ValueError("hybrid receipt lost exact fit or probe coverage")
        best, selected, stale = choose(best, stale, i, read["loss"])
        best_pass = selected or best_pass
        if stale != row["stale"]:
            raise ValueError("hybrid receipt changed the plateau rule")
    if (best_pass != result["best_pass"] or stale < PATIENCE
            or saved["step"] != best_pass * sum(config["tiles"].values())):
        raise ValueError("hybrid endpoint is not the signed best plateau pass")
    return saved


def train(args):
    tapes, capacities, rank_binding, binding = tapes_for(args)
    probe = tapes.pop("probe")
    parent = checked_reachable_endpoint(args.reachable / "fit", args.audit)
    config = {
        "format": FORMAT, "model": parent["config"]["model"], "carriers": parent["config"]["carriers"],
        "adducts": list(probe.adducts), "frozen_v5": V5_SHA,
        "initializer": receipt.file_digest(args.reachable / "fit/ema_fixed.pt"), "guard": binding["guard"],
        "positive_scans": binding["inventory_scans"], "rank_queries": rank_binding["queries"],
        "rank_candidates": rank_binding["drawings"], "tiles": {role: len(tape) for role, tape in tapes.items()},
        "capacity": capacities, "rank_scale": RANK_SCALE, "rank_weight": RANK_WEIGHT,
        "native": {k: t.native_digest for k, t in (tapes | {"probe": probe}).items()},
        "reach": {k: t.digest for k, t in (tapes | {"probe": probe}).items()},
        "source": receipt.source_digests(),
    }
    args.out.mkdir(exist_ok=False, parents=True)
    receipt.write(args.out / "config.json", config)
    use_expandable_segments()
    use_blocking_sync()
    device = training_device()
    torch.manual_seed(SEED)
    model = make_model(config).to(device)
    loaded = model.load_state_dict(parent["weights"], strict=False)
    if set(loaded.missing_keys) != {"residual_gate.weight", "residual_gate.bias"} or loaded.unexpected_keys:
        raise ValueError("hybrid initialization differs outside the new residual gate")
    del parent
    params = [p for p in model.parameters() if p.requires_grad]
    lr = torch.tensor(LR, device=device)
    optimizer = torch.optim.AdamW(params, lr=lr, fused=True, capturable=True, weight_decay=.02)
    ema = EMA(params, decay=.5 ** (2 / sum(config["tiles"].values())), fused=True)
    pool = torch.cuda.graph_pool_handle()
    metric = torch.empty(5, dtype=torch.float64, device=device)
    calls = {}
    for role, tape in tapes.items():
        average = config["positive_scans" if role == "positive" else "rank_queries"] / len(tape)
        calls[role] = [BucketStep(StaticBatch(cap, device),
                                  compiled(Objective(model, cap, role, average), variants=2, fullgraph=True),
                                  optimizer, metric, clip=1., ema=ema, pool=lambda: pool) for cap in tape.shapes]
    all_calls = [call for group in calls.values() for call in group]
    for call in all_calls:
        call.capture_ready = lambda: all(c.calls >= c.warmup for c in all_calls)
    reads = [GraphedForward(
        obj := Objective(model, cap, "probe"), compiled(obj, variants=2, fullgraph=True),
        StaticBatch(cap, device), torch.bfloat16, warmup=2,
    ) for cap in probe.shapes] if not args.profile else []
    ingress = PinnedIngress(max(tapes.values(), key=lambda t: max(c.layout()[1] for c in t.shapes)))
    rng = np.random.default_rng(SEED)
    warm, history, profile_events = [], [], []
    best, selected, stale, step = math.inf, None, 0, 0
    first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with usage.Scope() as scope, FitThroughput() as throughput:
        for i in range(1 if args.profile else args.max_passes):
            orders = schedule(tapes, rng, profile_cycles=args.cycles if args.profile else 0)
            lengths = list(map(len, orders.values()))
            streams = [iter(page_batches(tapes[k], ids, 1, epoch=i)) for k, ids in orders.items()]
            totals = torch.zeros((len(streams), 5), dtype=torch.float64, device=device)
            started = window = time.monotonic()
            width, captured = 0, True
            first.record()
            for j in range(max(lengths)):
                for lane, role in enumerate(orders):
                    if j >= lengths[lane]:
                        continue
                    idx, b, blob = next(streams[lane])
                    if idx != orders[role][j]:
                        raise ValueError("training moved a signed physical tile")
                    call = calls[role][b]
                    replaying = call.graph is not None
                    captured &= replaying
                    if call.calls == 0:
                        print(f"compile {role} shape {b} at step {step}", flush=True)
                    if args.profile and replaying:
                        a, z = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        a.record()
                        profile_events.append((role, b, a, z))
                    ingress.transfer(blob, call.batch)
                    lr.fill_(LR * min(1., (step + 1) / 64))
                    call(None)
                    if call.calls == call.warmup and all(c.graph is None for c in all_calls):
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                    totals[lane].add_(metric)
                    if args.profile and replaying:
                        z.record()
                    step += 1
                    width += 1
                    if width == (4 if args.profile else 32):
                        last.record()
                        last.synchronize()
                        if captured:
                            warm.append((window, time.monotonic() - window, width, first.elapsed_time(last)))
                        width, captured, window = 0, True, time.monotonic()
                        first.record()
            if width:
                last.record()
                last.synchronize()
                if captured:
                    warm.append((window, time.monotonic() - window, width, first.elapsed_time(last)))
            counts = totals.tolist()
            if not all(math.isfinite(x) for row in counts for x in row):
                raise ValueError("hybrid objective produced nonfinite statistics")
            if not args.profile and (counts[0][1:3] != [config["positive_scans"]] * 2
                                     or counts[1][1:3] != [config["rank_queries"], config["rank_candidates"]]):
                raise ValueError("hybrid fit did not cover the signed training denominators")
            updates = verify_update_counts(optimizer, ema, params, step)
            row = {"pass": i + 1, "counts": counts, "wall_s": time.monotonic() - started, "updates": updates}
            if not args.profile:
                with ema.applied():
                    reading = probe_metrics(model, probe, reads, device, 1)
                    best, passed, stale = choose(best, stale, i + 1, reading["loss"])
                    if passed is not None:
                        selected = passed
                        save_atomic({"config": config, "step": step, "weights": to_cpu(model.state_dict())},
                                    args.out / "best_probe_ema.pt")
                row |= {"probe": reading, "stale": stale}
            print(json.dumps(row), flush=True)
            history.append(row)
            if stale >= PATIENCE:
                break
        measured = throughput.packed_report(warm)
    format_ = "profile" if args.profile else ("probe_plateau" if stale >= PATIENCE else "budget_before_plateau")
    result = {"format": FORMAT, "stop": format_, "history": history, "best_pass": selected,
              "guard": binding["guard"], "fit": measured, "usage": scope.report(),
              "vram_gib": torch.cuda.max_memory_reserved() / 2**30}
    if args.profile:
        samples = {}
        for role, bucket, a, z in profile_events:
            samples.setdefault((role, bucket), []).append(a.elapsed_time(z))
        result["weighted_cuda_pass_s"] = sum(np.mean(values) * (tapes[role].base.steps.bucket == bucket).sum() / 1000
                                             for (role, bucket), values in samples.items())
    if format_ == "probe_plateau":
        endpoint = (args.out / "best_probe_ema.pt").rename(args.out / "ema_fixed.pt")
        result["checkpoint"] = receipt.file_digest(endpoint)
    receipt.write(args.out / "result.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    for key in ("native", "positive", "reachable", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--cycles", type=int, default=12)
    p.add_argument("--max-passes", type=int, default=10)
    add_fit_paths(p)
    args = p.parse_args()
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("hybrid fit requires mlq and gpuscope")
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, check_unsealed(v))
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    outcome = train(args)
    print(json.dumps(outcome), flush=True)
    if outcome["stop"] == "budget_before_plateau":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
