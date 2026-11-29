"""Refit Arm A on the sealed all-fold V4 roster and publish its plateau endpoint."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.compile_cache import grant
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled
from casmi.specworld.data import check_unsealed
from casmi.specworld.fragment_reader import FragmentReader, reciprocal_ranks
from casmi.specworld.training import (
    V4_EPOCH_OWNERS,
    V4_FIT_LIMIT_S,
    V4_MIN_GPU_BUSY_PCT,
    BucketStep,
    FitThroughput,
    training_device,
)
from casmi.training import EMA
from scripts.forward_v3.train import verify_update_counts
from scripts.specworld.fragment_reader_roster import FORMAT as ROSTER_FORMAT
from scripts.specworld.fragment_reader_roster import POOLS
from scripts.specworld.prepare_fragment_reader_acquisitions import open_acquisitions
from scripts.specworld.prepare_fragment_reader_drawings import open_drawings
from scripts.specworld.profile_fragment_reader import objective, reader_config
from scripts.specworld.train_fragment_reader import (
    LIMITS,
    OWNERS,
    ROOT,
    VAL_MIN_GAIN,
    VAL_PATIENCE,
    WIDTH,
    Feed,
    plateau_roles,
    prefetch,
    save,
    scores,
    shapes,
    split_update,
    standalone_loss,
)

FORMAT = "casmi-specreader-frag-v4-v1"
ROSTER_SHA256 = "5ca2e6ab882f144d214c5eb04fe20c93d76c0363a3e73db43d74cf3ceaaf1c63"
FOLDS = 4
INTERLEAVE = 32


def admit_roster(root):
    """Bind every partition to the published combined root seal."""
    path = check_unsealed(root / "manifest.json")
    stamp = receipt.file_digest(path)
    if stamp["sha256"] != ROSTER_SHA256:
        raise ValueError("full fit requires the registered all-fold roster seal")
    spec = json.loads(path.read_text())
    if (spec["format"] != ROSTER_FORMAT or spec["owners"] != V4_EPOCH_OWNERS
            or spec["source_flags"] != POOLS or len(spec["parts"]) != FOLDS):
        raise ValueError("wrong complete V4 roster")
    for fold, part in enumerate(spec["parts"]):
        if part["fold"] != fold or part["path"] != f"fold-{fold}":
            raise ValueError("full fit requires every canonical fold once")
        require_digest(check_unsealed(root / part["path"] / "manifest.json"), part["manifest"])
    return spec, stamp


def validation_mask(roles):
    """Preserve the quarter selection owners and exclude their exact negative keys globally."""
    fold0 = roles["fold"].to_numpy() == 0
    held = np.zeros(len(roles), bool)
    held[fold0] = plateau_roles(roles["component_key"].to_numpy()[fold0])
    return held


class JoinedFeed:
    """Interleave adjacent groups of fold tiles while each physical bank stays mapped."""

    def __init__(self, feeds):
        self.feeds = feeds

    def stage(self, item):
        fold, desc = item
        return fold, self.feeds[fold].stage(desc)

    def collate(self, staged, pin):
        fold, inner = staged
        return self.feeds[fold].collate(inner, pin)

    def epoch(self, epoch):
        plans = [feed.epoch(epoch) for feed in self.feeds]
        for start in range(0, max(map(len, plans)), INTERLEAVE):
            for off in range(FOLDS):
                fold = (start // INTERLEAVE + off) % FOLDS
                for item in plans[fold][start:start + INTERLEAVE]:
                    yield fold, item


def open_banks(roster, quarter, banks, out, specs):
    root, root_digest = admit_roster(roster)
    route = json.loads(check_unsealed(ROOT / "manifest.json").read_text())
    roles_path = require_digest(check_unsealed(ROOT / "keys.parquet"), route["outputs"]["keys.parquet"])
    roles = pl.read_parquet(roles_path).sort("qid")
    if len(roles) != V4_EPOCH_OWNERS or roles["qid"].n_unique() != V4_EPOCH_OWNERS:
        raise ValueError("full role table does not describe the registered V4 population")
    held = validation_mask(roles)
    veto = roles["metric_key"].to_numpy()[held].astype("U14")
    feeds, binding = [], []
    for part in root["parts"]:
        fold = part["fold"]
        base = quarter if fold == 0 else banks / part["path"]
        drawing, acquisition = (check_unsealed(base / name) for name in ("drawings", "acquisitions"))
        draw_spec = json.loads((drawing / "manifest.json").read_text())
        acq_spec = json.loads((acquisition / "manifest.json").read_text())
        if (draw_spec["inputs"]["roster"]["manifest"] != part["manifest"]
                or draw_spec["inputs"]["roster"]["route"] != acq_spec["swaps"]["roles_manifest"]
                if "roles_manifest" in acq_spec["swaps"] else
                draw_spec["inputs"]["roster"]["manifest"] != part["manifest"]):
            raise ValueError("drawing bank receipt differs from the sealed roster or acquisition route")
        if acq_spec["swaps"]["roles"] != route["outputs"]["keys.parquet"] or acq_spec["fold"] != fold:
            raise ValueError("acquisition bank receipt differs from its signed fold")
        draws, acqs = open_drawings(drawing), open_acquisitions(acquisition)
        part_mask = roles["fold"].to_numpy() == fold
        part_roles = roles.filter(part_mask)
        if (len(part_roles) != part["owners"] or not np.array_equal(draws.qids, part_roles["qid"].to_numpy())
                or not np.array_equal(acqs.qids, draws.qids)):
            raise ValueError("full fit banks do not cover their exact signed route")
        feed = Feed(draws, acqs, part_roles["metric_key"].to_numpy().astype("U14"), held[part_mask], specs)
        if fold:
            feed.veto = np.isin(feed.proposal_keys, veto)
        feeds.append(feed)
        binding.append({"fold": fold, "drawings": draws.binding, "acquisitions": acqs.binding})
    path = out / "manifest.json"
    sealed = {
        "format": FORMAT, "scope": "full_v4", "roster": root_digest,
        "roles": receipt.file_digest(roles_path), "banks": binding,
        "owners": len(roles), "validation_owners": int(held.sum()), "training_owners": int((~held).sum()),
        "held_components": roles.filter(held)["component_key"].unique().sort().to_list(),
        "quarter_driver": receipt.file_digest(Path(split_update.__code__.co_filename)),
        "driver": receipt.file_digest(Path(__file__)), "mining": list(LIMITS),
        "val_patience": VAL_PATIENCE, "val_min_gain": VAL_MIN_GAIN,
    }
    if not path.exists():
        receipt.write(path, sealed)
    elif json.loads(path.read_text()) != sealed:
        raise ValueError("full V4 input bindings changed across resume")
    return JoinedFeed(feeds), receipt.file_digest(path), sealed["training_owners"], sealed["validation_owners"]


def finish(out, binding, history, updates, scope):
    selected, best = out / "selected.pt", out / "best.pt"
    if not best.exists():
        os.link(selected, best)
    elif not best.samefile(selected):
        raise ValueError("full endpoint differs from the plateau selection")
    active = history[1:] or history
    samples = sum(x["timing"]["warm_gpu_busy_samples"] for x in active)
    busy = (sum(x["timing"]["warm_gpu_busy_samples"] * (x["timing"]["warm_gpu_busy_pct"] or 0.)
                for x in active) / samples if samples else None)
    best_epoch = min(active, key=lambda x: x["training_wall_s"])["training_wall_s"]
    receipt.write(out / "result.json", {
        "format": FORMAT, "full_v4": True, "endpoint": "validation_plateau", "fit_manifest": binding,
        "checkpoint": receipt.file_digest(best), "epochs": history[-1]["epoch"], "updates": updates, "history": history,
        "warm_gpu_busy_pct": busy, "warm_gpu_busy_samples": samples, "fastest_active_epoch_wall_s": best_epoch,
        "throughput_target_met": busy is not None and busy >= V4_MIN_GPU_BUSY_PCT and best_epoch <= V4_FIT_LIMIT_S,
        "usage": scope.report(),
    })


def fit(roster, quarter, banks, out):
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("full reader GPU work requires mlq and gpuscope")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        raise FileExistsError(out)
    specs = shapes()
    joined, binding, training_owners, validation_owners = open_banks(roster, quarter, banks, out, specs)
    evaluate = joined.feeds[0]
    valid_desc = evaluate.epoch(0, validate=True)
    device = training_device()
    torch.manual_seed(2603)
    model = FragmentReader(reader_config()).to(device).train()
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=torch.tensor(3e-4, device=device), fused=True, capturable=True, weight_decay=0.)
    ema = EMA(params, decay=.99, fused=True)
    last = out / "last.pt"
    step, start, best, bad, history = 0, 0, math.inf, 0, []
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if state["fit_manifest"] != binding:
            raise ValueError("full resume checkpoint is outside these signed folds")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        ema.load_state_dict(state["ema"])
        step, start, best, bad, history = (state[k] for k in ("step", "epoch", "best", "bad", "history"))

    pool = torch.cuda.graph_pool_handle()
    update, assess, tail = [], [], []
    for s in specs:
        batch = StaticBatch(s, device)
        fn = compiled(lambda x, s=s: objective(model, s, x, mining=(None, LIMITS)), variants=2, fullgraph=True)
        update.append(BucketStep(batch, fn, opt, torch.empty(4, device=device), clip=1., ema=ema, pool=lambda: pool))
        score = compiled(lambda x, s=s: scores(model, s, x), variants=4, fullgraph=True)
        assess.append(GraphedForward(model, score, batch, torch.bfloat16, pool=lambda: pool))
        tail.append(score)

    workers = max(1, min(4, grant() - 1))
    with ThreadPoolExecutor(workers) as threads, FitThroughput() as throughput, usage.Scope() as scope:
        if bad >= VAL_PATIENCE:
            finish(out, binding, history, verify_update_counts(opt, ema, params, step), scope)
            return
        for epoch in count(start + 1):
            seen, nstep = 0, 0
            epoch_start = time.monotonic()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for tier, n, bufs in prefetch(joined, joined.epoch(epoch), threads, workers * 2):
                if nstep == 32:
                    torch.cuda.synchronize()
                    warm_start = time.monotonic()
                    begin.record()
                if len(bufs) > 1:
                    split_update(bufs, update[tier].batch, tail[tier], opt, ema, params)
                else:
                    update[tier](bufs[0])
                seen += n
                nstep += 1
            end.record()
            end.synchronize()
            wall = time.monotonic()
            timing = throughput.packed_report([(warm_start, wall - warm_start, nstep - 32, begin.elapsed_time(end))])
            step += nstep
            updates = verify_update_counts(opt, ema, params, step)
            if seen != training_owners:
                raise RuntimeError("full V4 training epoch omitted signed owners")

            with ema.applied(), torch.no_grad():
                total = torch.zeros((), device=device)
                rr_sum, rr_bags = torch.zeros((), device=device), torch.zeros((), device=device)
                validated = 0
                for tier, n, bufs in prefetch(evaluate, valid_desc, threads, workers * 2):
                    right = torch.zeros((OWNERS, WIDTH), device=device)
                    for buf in bufs:
                        result, _ = assess[tier](buf)
                        right.add_(result)
                    views = assess[tier].batch.views
                    total.add_(standalone_loss(right, right, views, False) * n)
                    rr, competitive = reciprocal_ranks(right, views["positive"], views["valid"])
                    rr_sum.add_(rr.sum())
                    rr_bags.add_(competitive.sum())
                    validated += n
                val = total.item() / validated
                val_mrr = (rr_sum / rr_bags).item()
                if not math.isfinite(val) or validated != validation_owners:
                    raise RuntimeError("incomplete or nonfinite full-fit validation")
                if val < best:
                    save(out / "selected.pt", {"model": model.state_dict(), "format": FORMAT, "full_v4": True,
                                               "epoch": epoch, "fit_manifest": binding})
            bad = bad + 1 if val >= best - VAL_MIN_GAIN else 0
            best = min(best, val)
            report = {"epoch": epoch, "val_loss": val, "val_mrr": val_mrr, "best_val_loss": best, "plateau_checks": bad,
                      "training_owners": seen, "validation_owners": validated, "steps": nstep,
                      "training_wall_s": wall - epoch_start, "epoch_wall_s": time.monotonic() - epoch_start,
                      "timing": timing}
            history.append(report)
            print(json.dumps(report), flush=True)
            save(last, {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "epoch": epoch, "best": best, "bad": bad, "history": history,
                        "fit_manifest": binding})
            if bad >= VAL_PATIENCE:
                finish(out, binding, history, updates, scope)
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "quarter", "banks", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    fit(*(check_unsealed(getattr(args, name)) for name in ("roster", "quarter", "banks", "out")))


if __name__ == "__main__":
    main()
