"""Fit one normalized connected-origin and listwise lattice model."""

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
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled, use_blocking_sync, use_expandable_segments
from casmi.forward.model import ForwardConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.lattice_reachability import ReachableLatticePhysics
from casmi.specworld.physics_lattice import _sparse_lse
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.training import EMA
from scripts.forward_v3.train import SEED, verify_update_counts
from scripts.specworld.lattice_batches import LatticeTape, expand_graph
from scripts.specworld.lattice_capacity import rebucket_replay
from scripts.specworld.lattice_reach_tape import ReachTape
from scripts.specworld.physics_data import REBIND
from scripts.specworld.prepare_lattice_reach import fit_sources, verify_probe_native
from scripts.specworld.prepare_physics_v6 import add_fit_paths
from scripts.specworld.train_physics_v6 import (
    CE_WEIGHT,
    INFORMATIVE_WEIGHT,
    PinnedIngress,
    checked_endpoint,
    page_batches,
    verify_fit_tiles,
)

FORMAT = "casmi-lattice-reachable-listwise-v1"
LR = 2e-4
RANK_WEIGHT = .25
RANK_SCALE = 4.
PATIENCE = 2
MIN_IMPROVEMENT = .003
START_SHA = "1c3f1f400f81d4f4216340427ea92b796194b3c7429dc2e3bdd4e36aecf5bb73"


def listwise(score, group, valid, truth, scans, scale=RANK_SCALE):
    logits = score * scale
    log_z = _sparse_lse(logits, group, scans, valid)
    width = score.new_zeros(scans).index_add(0, group, valid.to(score.dtype))
    comparable = truth & (width[group] > 1)
    error = (log_z[group] - logits).masked_fill(~comparable, 0.)
    return error.sum(), comparable.sum()


class Objective(nn.Module):
    def __init__(self, model, shape, role, average=1.):
        super().__init__()
        self.model, self.shape, self.role, self.average = model, shape, role, average

    def forward(self, v):
        out = self.model(v | expand_graph(v, self.shape))
        valid, truth = v["inst_valid"], v["truth_instance"]
        ll = out["spec_ll"]
        if self.role == "positive":
            count = valid.sum()
            nll = -ll.sum()
            value = (nll - INFORMATIVE_WEIGHT * out["informative_ll"].sum()) / self.average
            return value + CE_WEIGHT * out["ce_loss"], torch.stack((nll.detach(), count, valid.sum())).double()
        nll, count = listwise(ll, v["i_spec"].long(), valid, truth, self.shape.scans)
        if self.role == "rank":
            return RANK_WEIGHT * nll / self.average, torch.stack((nll.detach(), count, valid.sum())).double()
        return torch.stack((-ll.masked_fill(~truth, 0.).sum(), truth.sum(), nll, count)).double()


def issue_list_tape(directory, positive_binding, role):
    seal = json.loads((directory / "base/manifest.json").read_text())
    binding = seal["binding"]
    if (binding["role"] != role or any(binding[k] != value for k, value in positive_binding.items())
            or (role == "rank" and binding["rivals"]["audit"] != positive_binding["guard"])
            or (role == "probe-rank" and (any(binding["fit_overlap"].values()) or binding["probe_scans"] != 167))):
        raise ValueError("candidate list does not bind the signed V4 and probe scopes")
    tape = LatticeTape(directory / "base", binding)
    if tape.counts["instances"]["total"] != binding["drawings"]:
        raise ValueError("same-formula tape changed registered drawing counts")
    return tape


def probe_metrics(model, tape, runners, device, workers):
    with torch.no_grad():
        ordered = np.arange(len(tape))
        vals = torch.zeros(4, dtype=torch.float64, device=device)
        ingress = PinnedIngress(tape)
        for _, bucket, raw in page_batches(tape, ordered, workers):
            runner = runners[bucket]
            ingress.transfer(raw, runner.batch)
            vals.add_(runner(None))
        nll, answers, rank, groups = vals.tolist()
    if answers != 167 or not groups or not all(map(math.isfinite, (nll, rank))):
        raise ValueError("invalid independent probe score or target coverage")
    return {"nll": nll / answers, "rank_ce": rank / groups, "groups": int(groups),
            "loss": nll / answers + RANK_WEIGHT * rank / groups}


def schedule(tapes, rng, *, profile_cycles=0):
    orders = {}
    for role, tape in tapes.items():
        if profile_cycles:
            work = np.array([8 * cap.prefixes + cap.edges for cap in tape.actual])
            assignment = tape.base.steps.bucket
            tiles = []
            for b in np.unique(assignment):
                ids = np.flatnonzero(assignment == b)
                tiles.append(int(ids[np.argsort(work[ids], kind="stable")[len(ids) // 2]]))
            orders[role] = np.repeat(tiles, profile_cycles)
        else:
            orders[role] = rng.permutation(len(tape))
        order = orders[role]
        buckets = tape.base.steps.bucket[order]
        head = np.concatenate([np.flatnonzero(buckets == b)[:2] for b in np.unique(buckets)])
        use = np.ones(len(order), bool)
        use[head] = False
        orders[role] = np.r_[order[head], order[use]]
    return orders


def fit(args):
    epoch, binding, _ = fit_sources(args)
    base = LatticeTape(args.positive, binding | {"role": "fit"})
    verify_fit_tiles(base, epoch, profile=False)
    rank, probe = (issue_list_tape(d, binding, role) for d, role in (
        (args.rank, "rank"), (args.probe, "probe-rank"),
    ))
    _, native_probe = verify_probe_native(args.data, probe.binding["selection"], base.adducts)
    if probe.binding["native"] != native_probe:
        raise ValueError("staged independent probe lost its signed native spectrum generation")
    capacities = {role: rebucket_replay({role: tape})[role] for role, tape in (
        ("positive", base), ("rank", rank), ("probe", probe),
    )}
    tapes = {"positive": ReachTape(base, args.positive_cut), "rank": ReachTape(rank, args.rank / "cut")}
    probe = ReachTape(probe, args.probe / "cut")
    if tapes["rank"].truth.sum() != rank.binding["queries"]:
        raise ValueError("rank candidate tape omitted an owner target")
    saved, parent = checked_endpoint(args.parent, args.audit)
    if parent["checkpoint"]["sha256"] != START_SHA or any(t.adducts != base.adducts for t in (*tapes.values(), probe)):
        raise ValueError("fit requires the signed v6 initialization and a shared adduct vocabulary")
    model_cfg = saved["config"]["model"]
    carriers = int(saved["config"]["carriers"])
    config = {
        "format": FORMAT, "model": model_cfg, "carriers": carriers, "adducts": base.adducts,
        "initializer": parent["checkpoint"], "guard": binding["guard"], "epoch": epoch.receipt,
        "positive_scans": binding["inventory_scans"], "rank_queries": rank.binding["queries"],
        "positive_tiles": len(tapes["positive"]), "rank_tiles": len(tapes["rank"]),
        "probe_queries": 167,
        "rank_candidates": rank.binding["drawings"], "tapes": {k: v.digest for k, v in tapes.items()},
        "probe": probe.digest, "capacity": capacities, "rank_weight": RANK_WEIGHT, "rank_scale": RANK_SCALE,
        "learning_rate": LR, "probe_stale_passes": PATIENCE, "probe_min_improvement": MIN_IMPROVEMENT,
        "seed": SEED, "source": receipt.source_digests(),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    receipt.write(args.out / "config.json", config)
    use_expandable_segments()
    use_blocking_sync()
    device = training_device()
    torch.manual_seed(SEED)
    model = ReachableLatticePhysics(ForwardConfig(**model_cfg), n_carriers=carriers).to(device)
    loaded = model.load_state_dict(saved["weights"], strict=False)
    if set(loaded.missing_keys) != {"cut_route.weight", "cut_route.bias"} or loaded.unexpected_keys:
        raise ValueError("parent weights differ outside the registered reachability route")
    del saved
    params = list(model.parameters())
    lr = torch.tensor(LR, device=device)
    optimizer = torch.optim.AdamW(params, lr=lr, fused=True, capturable=True, weight_decay=.02)
    per_pass = sum(len(t) for t in tapes.values())
    ema = EMA(params, decay=.5 ** (2 / per_pass), fused=True)
    pool = torch.cuda.graph_pool_handle()
    metrics = torch.empty(3, dtype=torch.float64, device=device)
    average = {"positive": config["positive_scans"] / len(tapes["positive"]),
               "rank": config["rank_queries"] / len(tapes["rank"])}
    calls = {role: [BucketStep(StaticBatch(cap, device),
                              compiled(Objective(model, cap, role, average[role]), variants=2, fullgraph=True),
                              optimizer, metrics, clip=1., ema=ema, pool=lambda: pool)
                    for cap in tape.shapes] for role, tape in tapes.items()}
    all_calls = [call for group in calls.values() for call in group]
    for call in all_calls:
        call.capture_ready = lambda: all(c.calls >= c.warmup for c in all_calls)
    eval_calls = [GraphedForward(
        eval_model := Objective(model, cap, "probe"), compiled(eval_model, variants=2, fullgraph=True),
        StaticBatch(cap, device), torch.bfloat16, warmup=2,
    ) for cap in probe.shapes] if not args.profile else []
    ingest = PinnedIngress(max(tapes.values(), key=lambda tape: max(c.layout()[1] for c in tape.shapes)))
    rng = np.random.default_rng(SEED)
    step, stale, best_epoch, best = 0, 0, None, math.inf
    histories, warm, profile_events = [], [], []
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with usage.Scope() as scope, FitThroughput() as throughput:
        for e in range(1 if args.profile else args.max_passes):
            t0 = time.monotonic()
            orders = schedule(tapes, rng, profile_cycles=args.cycles if args.profile else 0)
            streams = {role: iter(page_batches(tape, orders[role], args.workers, epoch=e))
                       for role, tape in tapes.items()}
            totals = torch.zeros((len(tapes), 3), device=device, dtype=torch.float64)
            widths = [len(order) for order in orders.values()]
            warmed, advances = 0, 0
            windows = 4 if args.profile else 32
            captured = True
            started = time.monotonic()
            begin.record()
            for i in range(max(widths)):
                for j, (role, stream) in enumerate(streams.items()):
                    if i >= widths[j]:
                        continue
                    idx, bucket, batch = next(stream)
                    if idx != orders[role][i]:
                        raise ValueError("fit reordered signed steps")
                    call = calls[role][bucket]
                    if call.calls == 0:
                        print(f"compile {role} shape {bucket} at step {step}", flush=True)
                    replaying = call.graph is not None
                    captured &= replaying
                    if args.profile and replaying:
                        start_event = torch.cuda.Event(enable_timing=True)
                        finish_event = torch.cuda.Event(enable_timing=True)
                        start_event.record()
                        profile_events.append((role, bucket, start_event, finish_event))
                    ingest.transfer(batch, call.batch)
                    lr.fill_(LR * min(1., (step + 1) / 64))
                    call(None)
                    if call.calls == call.warmup and all(c.graph is None for c in all_calls):
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                    totals[j].add_(metrics)
                    if args.profile and replaying:
                        finish_event.record()
                    step += 1
                    advances += 1
                    if advances == windows:
                        end.record()
                        end.synchronize()
                        if captured:
                            warm.append((started, time.monotonic() - started, advances, begin.elapsed_time(end)))
                            warmed += advances
                        started, advances, captured = time.monotonic(), 0, True
                        begin.record()
            if advances and captured:
                end.record()
                end.synchronize()
                warm.append((started, time.monotonic() - started, advances, begin.elapsed_time(end)))
                warmed += advances
            observed = totals.tolist()
            expected = [sum(t.actual[i].instances for i in orders[k]) for k, t in tapes.items()]
            if [r[2] for r in observed] != expected or not all(math.isfinite(r[0]) for r in observed):
                raise RuntimeError("fit lost an embargoed physical pair or produced nonfinite likelihood")
            if not args.profile and [r[1] for r in observed] != [config["positive_scans"], config["rank_queries"]]:
                raise RuntimeError("full pass did not read each positive and rank target")
            counters = verify_update_counts(optimizer, ema, params, step)
            record = {"pass": e + 1, "wall_s": time.monotonic() - t0, "counts": observed,
                      "captured_steps": warmed, "updates": counters}
            if not args.profile:
                with ema.applied():
                    reading = probe_metrics(model, probe, eval_calls, device, args.workers)
                    record["probe"] = reading
                    if reading["loss"] < best - MIN_IMPROVEMENT:
                        best, best_epoch, stale = reading["loss"], e + 1, 0
                        save_atomic({"config": config, "step": step, "weights": to_cpu(model.state_dict())},
                                    args.out / "best_probe_ema.pt")
                    else:
                        stale += 1
                record["stale"] = stale
            histories.append(record)
            print(json.dumps(record), flush=True)
            if stale >= PATIENCE:
                break
        costs = throughput.packed_report(warm)
    result = {"format": FORMAT, "scope": scope.report(), "fit": costs, "history": histories,
              "best_epoch": best_epoch, "guard": binding["guard"], "stop": "profile" if args.profile else (
                  "probe_plateau" if stale >= PATIENCE else "budget_before_plateau")}
    if args.profile:
        measured = {}
        for role, bucket, start, finish in profile_events:
            measured.setdefault((role, bucket), []).append(start.elapsed_time(finish))
        result["buckets"] = {
            role: [{"bucket": bucket, "mean_cuda_ms": float(np.mean(measured[role, bucket])),
                    "tiles_per_pass": int((tape.base.steps.bucket == bucket).sum())}
                   for bucket in range(len(tape.shapes)) if (role, bucket) in measured]
            for role, tape in tapes.items()
        }
        result["weighted_cuda_pass_s"] = sum(b["mean_cuda_ms"] * b["tiles_per_pass"] / 1000
                                             for rows in result["buckets"].values() for b in rows)
    if result["stop"] == "probe_plateau":
        best_path = args.out / "best_probe_ema.pt"
        endpoint = best_path.rename(args.out / "ema_fixed.pt")
        result["checkpoint"] = receipt.file_digest(endpoint)
    receipt.write(args.out / "result.json", result)
    return result


def checked_reachable_endpoint(run, audit):
    from casmi.aligned.feedback_contract import require_digest

    record_path = check_unsealed(run / "result.json")
    record = json.loads(record_path.read_text())
    if (record["format"] != FORMAT or record["stop"] != "probe_plateau"
            or record["guard"] != receipt.file_digest(audit)):
        raise ValueError("reachable lattice requires the completed independent plateau")
    path = require_digest(check_unsealed(run / "ema_fixed.pt"), record["checkpoint"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    if (config["guard"] != record["guard"] or config["initializer"]["sha256"] != START_SHA
            or config["positive_scans"] != 1_601_698 or config["probe_stale_passes"] != PATIENCE):
        raise ValueError("reachable lattice endpoint is not bound to the admitted V4 assay")
    best, selected, stale = math.inf, None, 0
    for i, row in enumerate(record["history"], 1):
        counts = row["counts"]
        measure = row["probe"]
        value = measure["loss"]
        step = i * (config["positive_tiles"] + config["rank_tiles"])
        updates = row["updates"]
        if (updates["adamw"] != step or updates["ema"] != step
                or not 1 <= measure["groups"] <= config["probe_queries"]
                or not math.isclose(value, measure["nll"] + RANK_WEIGHT * measure["rank_ce"], abs_tol=1e-12)):
            raise ValueError("reachable endpoint changed optimizer coverage or its joint criterion")
        if (counts[0][1:] != [config["positive_scans"]] * 2 or
                counts[1][1:] != [config["rank_queries"], config["rank_candidates"]] or not math.isfinite(value)):
            raise ValueError("reachable endpoint changed the audited training denominator")
        if value < best - MIN_IMPROVEMENT:
            best, selected, stale = value, i, 0
        else:
            stale += 1
        if row["stale"] != stale or row["pass"] != i:
            raise ValueError("reachable endpoint changed the registered probe rule")
    if selected != record["best_epoch"] or stale < PATIENCE:
        raise ValueError("reachable endpoint fails independent plateau")
    if saved["step"] != record["history"][selected - 1]["updates"]["adamw"]:
        raise ValueError("released weights do not identify the best probe pass")
    return saved

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("positive", "positive-cut", "rank", "probe", "parent", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--cycles", type=int, default=12)
    p.add_argument("--max-passes", type=int, default=6)
    p.add_argument("--data", type=Path, default=Path("data"))
    add_fit_paths(p)
    args = p.parse_args()
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("reachable lattice fit must run under mlq and gpuscope")
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, check_unsealed(v))
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    outcome = fit(args)
    print(json.dumps(outcome), flush=True)
    if outcome["stop"] == "budget_before_plateau":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
