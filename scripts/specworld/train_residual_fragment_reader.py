"""Fit a listwise fragment-reader residual on frozen Forward-v4.0, against near-first rivals, to a plateau.

A candidate's score is the sum over its acquisitions of Forward-v4.0's served log-likelihood (the sealed anchor,
`anchor_fragment_reader.py`) plus a reader residual whose gate starts at zero, so the fit starts as Forward-v4.0
exactly. The residual reads every measured peak with its subformula annotations, the acquisition's collision energy
and its instrument domain. Rivals are Arm B's near-first pool (WL radius-2 Jaccard to the truth). Training owners
draw `TRAIN_WIDTH - 1` of their 32 nearest each visit. The validation owners (Arm B's anchors under copy closure)
keep their 63 nearest and are scored on all of them.

The listwise loss reads the anchored score. The donor null and swap covariance read only the residual under the
recipient's signed donor spectra, so they stop the residual from learning a spectrum-free candidate prior without
asking it to cancel Forward-v4.0's own donor-spectrum preferences.

Every epoch reads, with the EMA weights:
- validation listwise loss (the plateau and selection criterion), and MRR of the anchor alone and anchored;
- MRR by source (catalogue, generated) and under donor spectra, anchored, anchor alone and residual alone;
- the W1-200 near-first cases: anchored against Forward-v4.0's archived scores, paired by formula family.
The anchor carries a learned scale that starts at one, so the residual can also recalibrate Forward-v4.0's
confidence without changing its starting ranking.
The fit stops after epoch one if the W1-200 paired delta is not positive.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import count
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.compile_cache import grant
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled
from casmi.e2s.kpack import COSTS, PackedSpectra, RaggedShape
from casmi.forward.data import N_PEAK_FEATURES
from casmi.metric import grouped_rr
from casmi.specworld.data import check_unsealed
from casmi.specworld.fragment_reader import (
    FragmentReader,
    listwise_loss,
    pool_acquisitions,
    reciprocal_ranks,
)
from casmi.specworld.training import V4_MIN_GPU_BUSY_PCT, BucketStep, FitThroughput, training_device
from casmi.training import EMA
from scripts.forward_v3.train import verify_update_counts
from scripts.iso_unified.evaluate import paired
from scripts.specworld.anchor_fragment_reader import open_anchor
from scripts.specworld.fragment_reader_roster import near_first_validation
from scripts.specworld.profile_fragment_reader import ProfileShape, reader_config
from scripts.specworld.read_fragment_reader import V6_REPORT, _release
from scripts.specworld.score_fragment_reader import PLAN_FORMAT, ScoringTiles, lane_terms
from scripts.specworld.train_fragment_reader import (
    BASE,
    ROOT,
    VAL_MIN_GAIN,
    VAL_PATIENCE,
    Feed,
    prefetch,
    save,
    split_update,
    warm_first,
)

FORMAT = "casmi-specreader-frag-residual-v1"
TRAIN_WIDTH, TRAIN_OWNERS = 16, 12
VAL_WIDTH, VAL_OWNERS = 64, 4
CASES = Path("data/tmp/specreader_analog_20261128/near-first/final-cases")
W1_FORWARD = 0.5832942441072713
GENERATED = 6  # Writer (2) and edit (4) source bits; catalogue is 1
LR = 3e-4


def tile_shapes(owners, width):
    return tuple(
        ProfileShape(RaggedShape.from_caps(dict(zip(COSTS, cap.tolist(), strict=True)), 128, 256, N_PEAK_FEATURES),
                     owners, width, 1, int(cap[-1]), with_source_flags=True, anchored=True)
        for cap in (BASE, BASE * 2)
    )


def near_proposals(offsets, owners, k, veto, seed):
    """`k` distinct admissible rivals per owner, uniformly without replacement, in bank order."""
    lo, counts = offsets[owners], np.diff(offsets)[owners]
    width = int(counts.max())
    j = np.arange(width)
    index = lo[:, None] + j
    ok = (j < counts[:, None]) & ~veto[np.minimum(index, len(veto) - 1)]
    keys = np.random.default_rng(seed).random(index.shape)
    keys[~ok] = np.inf
    order = np.argsort(keys, axis=1, kind="stable")[:, :k]
    chosen = np.take_along_axis(index, order, 1)
    chosen = np.where(np.take_along_axis(ok, order, 1), chosen, -1)
    out = np.full((len(owners), k), -1, np.int64)
    out[:, :chosen.shape[1]] = chosen
    # Bank order, unused slots last.
    filled = np.where(out < 0, np.iinfo(np.int64).max, out)
    filled.sort(axis=1)
    return np.where(filled == np.iinfo(np.int64).max, -1, filled)


def lanes(model, s, v):
    """Anchored right score, anchor alone, and the residual and anchor under donor spectra, per (owner, cell)."""
    residual, counts = model(v, s.raw, v["annotations"], hits=s.hits, window_capacity=s.windows)
    torch._assert_async((counts["edge_overflow"] == 0) & (counts["hit_overflow"] == 0),
                        "residual reader native matching capacity overflow")
    n = s.owners * s.width
    anchor = model.anchor_scale() * v["anchor"].float()

    def pool(x, direction):
        return pool_acquisitions(x, v[f"cell_{direction}"], n).reshape(s.owners, s.width)

    return (pool(anchor + residual, "right"), pool(anchor, "right"), pool(residual, "wrong"), pool(anchor, "wrong"),
            counts)


def train_loss(right, wrong_residual, views):
    return listwise_loss(right, views["positive"], views["valid"], wrong=wrong_residual,
                         wrong_valid=views["wrong_valid"])


def objective(model, s, v):
    right, _, wrong, _, counts = lanes(model, s, v)
    loss = train_loss(right, wrong, v)
    return loss, torch.stack((loss.detach(), *(c.float() for c in counts.values())))


class Evaluation:
    """Device accumulators for one validation pass."""

    NAMES = ("anchored", "anchor", "anchored_catalogue", "anchor_catalogue", "anchored_generated",
             "anchor_generated", "wrong_anchored", "wrong_anchor", "wrong_residual")

    def __init__(self, device):
        self.rr = {name: torch.zeros((), device=device) for name in self.NAMES}
        self.bags = {name: torch.zeros((), device=device) for name in self.NAMES}
        self.loss = torch.zeros((), device=device)
        self.owners = 0

    def add(self, right, anchor, wrong_residual, wrong_anchor, views, n):
        positive, valid, flags = views["positive"], views["valid"], views["source_flags"]
        self.loss.add_(listwise_loss(right, positive, valid) * n)
        self.owners += n
        catalogue = positive | ((flags & 1) != 0)
        generated = positive | ((flags & GENERATED) != 0)
        shared = valid & views["wrong_valid"]
        for name, scores, mask in (
                ("anchored", right, valid), ("anchor", anchor, valid),
                ("anchored_catalogue", right, valid & catalogue), ("anchor_catalogue", anchor, valid & catalogue),
                ("anchored_generated", right, valid & generated), ("anchor_generated", anchor, valid & generated),
                ("wrong_anchored", wrong_anchor + wrong_residual, shared), ("wrong_anchor", wrong_anchor, shared),
                ("wrong_residual", wrong_residual, shared)):
            rr, competitive = reciprocal_ranks(scores, positive, mask)
            self.rr[name].add_(rr.sum())
            self.bags[name].add_(competitive.sum())

    def report(self):
        bags = {name: int(b.item()) for name, b in self.bags.items()}
        return {"val_loss": self.loss.item() / self.owners, "owners": self.owners,
                "mrr": {name: (self.rr[name] / self.bags[name]).item() if bags[name] else None for name in self.NAMES},
                "bags": bags}


class W1Gate:
    """The W1-200 near-first cases on the locked W1 lane: Forward-v4.0's archived score plus the residual."""

    def __init__(self, held_plan: Path, model, device):
        prep = json.loads(check_unsealed(held_plan / "manifest.json").read_text())
        if prep["format"] != PLAN_FORMAT:
            raise ValueError("expected the sealed quarter held plan")
        current, stamp = _release(check_unsealed(Path(prep["v6_path"])), "casmi-specworld-physics-v6-held", V6_REPORT)
        if stamp != prep["v6"]:
            raise ValueError("the held plan used a different comparator release")
        manifest = json.loads(check_unsealed(CASES / "manifest.json").read_text())
        cases = pl.read_parquet(require_digest(check_unsealed(CASES / "w1.parquet"), manifest["outputs"]["w1.parquet"]))
        base = pl.read_parquet(require_digest(check_unsealed(Path(prep["v6_path"]) / "w1.parquet"),
                                              current["outputs"]["w1.parquet"]),
                               columns=["cell_index", "bag_id", "row", "formula", "forward_v4"])
        rows = cases.join(base.cast({"bag_id": cases.schema["bag_id"], "row": cases.schema["row"]}),
                          on=["bag_id", "row"], how="left", validate="1:1").sort("bag_id", "row")
        if rows["cell_index"].null_count() or rows["bag_id"].n_unique() != 200:
            raise ValueError("W1-200 cases left the locked W1 lane")
        self.rows = rows
        ids = rows["bag_id"].to_numpy()
        self.starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        self.truth, self.keys = rows["is_true"].to_numpy(), rows["key"].to_numpy()
        self.forward = rows["forward_v4"].to_numpy()
        self.forward_rr = grouped_rr(self.starts, self.truth, self.forward, self.keys)
        if abs(float(self.forward_rr.mean()) - W1_FORWARD) > 1e-9:
            raise ValueError("W1-200 Forward-v4.0 MRR differs from its sealed receipt")
        self.families = rows["formula"].to_numpy()[self.starts]
        cells = rows["cell_index"].to_numpy()
        self.terms = lane_terms(Path("data"), current, held_plan / "w1", "w1", prep["lanes"]["w1"]).restrict(cells)
        self.cells = cells
        self.runner = ScoringTiles(model, device)
        self.binding = {"cases": receipt.file_digest(CASES / "w1.parquet"), "held_plan": prep["v6"],
                        "forward_mrr": W1_FORWARD}

    def read(self):
        scores, timing = self.terms.score(self.runner)
        live = np.isfinite(scores)
        residual = pl.DataFrame({"cell_index": self.terms.cell[live], "residual": scores[live]}).group_by(
            "cell_index").agg(pl.col("residual").sum())
        joined = self.rows.select("cell_index").join(residual, on="cell_index", how="left", maintain_order="left")
        if joined["residual"].null_count():
            raise RuntimeError("a W1-200 drawing has no scored acquisition")
        scale = float(self.runner.model.anchor_scale())
        self.residual = self.rows.select("bag_id", "row", "cell_index").with_columns(
            joined["residual"], anchor_scale=pl.lit(scale))
        anchored = scale * self.forward + joined["residual"].to_numpy()
        rr = grouped_rr(self.starts, self.truth, anchored, self.keys)
        return {"mrr": float(rr.mean()), "forward_mrr": float(self.forward_rr.mean()),
                "paired": paired(rr - self.forward_rr, self.families, draws=5000), "tiles": timing["tiles"]}


def binding(drawings, acquisitions, anchor, held_plan, out, draws, acqs):
    route = json.loads(check_unsealed(ROOT / "manifest.json").read_text())
    path = require_digest(check_unsealed(ROOT / "keys.parquet"), route["outputs"]["keys.parquet"])
    roles = pl.read_parquet(path, columns=["qid", "fold", "metric_key"]).filter(pl.col("fold") == draws_fold(drawings))
    roles = roles.sort("qid")
    if not np.array_equal(draws.qids, roles["qid"].to_numpy()) or not np.array_equal(acqs.qids, draws.qids):
        raise ValueError("the residual fit needs the complete signed fold roster")
    validation = near_first_validation(Path("data"))
    held = np.isin(draws.qids, validation["qid"].to_numpy())
    near = json.loads(check_unsealed(drawings / "manifest.json").read_text())["near_first"]
    if near is None or int(held.sum()) != near["validation_owners"]:
        raise ValueError("validation owners differ from the near-first bank's deep owners")
    deep = np.diff(draws.offsets)
    if deep[~held].max() > near["depth"] or deep[held].max() > near["validation_depth"]:
        raise ValueError("the near-first bank exceeds its registered depths")
    stamp = {
        "format": FORMAT, "fold": acqs.fold, "owners": len(draws.qids), "validation_owners": int(held.sum()),
        "drawings": receipt.file_digest(drawings / "manifest.json"),
        "acquisitions": receipt.file_digest(acquisitions / "manifest.json"),
        "anchor": receipt.file_digest(anchor / "manifest.json"),
        "held_plan": receipt.file_digest(held_plan / "manifest.json"),
        "roles": receipt.file_digest(path), "code": receipt.file_digest(Path(__file__)),
        "train_shapes": [asdict(s) for s in tile_shapes(TRAIN_OWNERS, TRAIN_WIDTH)],
        "validation_shapes": [asdict(s) for s in tile_shapes(VAL_OWNERS, VAL_WIDTH)],
        "lr": LR, "patience": VAL_PATIENCE, "min_gain": VAL_MIN_GAIN,
    }
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(stamp)):
            raise ValueError("cannot resume with different residual fit inputs")
    else:
        receipt.write(path, stamp)
    return roles["metric_key"].to_numpy().astype("U14"), held, receipt.file_digest(path)


def draws_fold(drawings):
    return json.loads(check_unsealed(drawings / "manifest.json").read_text())["fold"]


def fit(drawings, acquisitions, anchor_dir, held_plan, out):
    from scripts.specworld.prepare_fragment_reader_acquisitions import open_acquisitions
    from scripts.specworld.prepare_fragment_reader_drawings import open_drawings

    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("residual reader GPU work requires mlq and gpuscope")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        raise FileExistsError(out)
    draws, acqs = open_drawings(drawings), open_acquisitions(acquisitions)
    anchor, anchor_off = open_anchor(anchor_dir, draws, acqs)
    anchor = np.array(anchor)
    served = PackedSpectra.load(anchor_dir / "spectra")
    if len(served.domain_id) != len(acqs.spectra.domain_id):
        raise ValueError("the served anchor slots differ from the acquisition bank")
    # The bank zeroes the library and domain; the residual reads each slot's signed instrument domain.
    acqs = replace(acqs, spectra=replace(acqs.spectra, domain_id=np.asarray(served.domain_id)))
    keys, held, stamp = binding(drawings, acquisitions, anchor_dir, held_plan, out, draws, acqs)
    train_specs, val_specs = tile_shapes(TRAIN_OWNERS, TRAIN_WIDTH), tile_shapes(VAL_OWNERS, VAL_WIDTH)
    feed = Feed(draws, acqs, keys, held, train_specs, anchor=anchor)
    val_feed = Feed(draws, acqs, keys, held, val_specs, anchor=anchor, scoring=True)
    if not np.array_equal(feed.owner_off, anchor_off):
        raise ValueError("the anchor layout disagrees with the feed")
    train_owners, val_owners = np.flatnonzero(~held), np.flatnonzero(held)
    val_proposals = near_proposals(draws.offsets, val_owners, VAL_WIDTH - 1, np.zeros_like(feed.veto), 0)
    if (np.diff(draws.offsets)[val_owners] != (val_proposals >= 0).sum(1)).any():
        raise ValueError("validation must read every banked near-first rival")
    val_desc = val_feed.tiles(val_owners, val_proposals, 0, validate=True, wrong=True)

    device = training_device()
    torch.manual_seed(2603)
    model = FragmentReader(reader_config(), domains=True, residual=True).to(device).train()
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=torch.tensor(LR, device=device), fused=True, capturable=True,
                            weight_decay=0.)
    ema = EMA(params, decay=.99, fused=True)
    saved = out / "last.pt"
    step, start, best, bad, history = 0, 0, math.inf, 0, []
    if saved.exists():
        state = torch.load(saved, map_location=device, weights_only=True)
        if state["fit_manifest"] != stamp:
            raise ValueError("wrong checkpoint for residual resume")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        ema.load_state_dict(state["ema"])
        step, start, best, bad, history = (state[k] for k in ("step", "epoch", "best", "bad", "history"))

    pool = torch.cuda.graph_pool_handle()
    update, tail, assess = [], [], []
    for s in train_specs:
        b = StaticBatch(s, device)
        fn = compiled(lambda x, s=s: objective(model, s, x), variants=2, fullgraph=True)
        update.append(BucketStep(b, fn, opt, torch.empty(4, device=device), clip=1., ema=ema, pool=lambda: pool))
        tail.append(compiled(lambda x, s=s: (lambda r: (r[0], r[2]))(lanes(model, s, x)), variants=4,
                             fullgraph=True))
    for s in val_specs:
        fn = compiled(lambda x, s=s: lanes(model, s, x)[:4], variants=4, fullgraph=True)
        assess.append(GraphedForward(model, fn, StaticBatch(s, device), torch.bfloat16, pool=lambda: pool))
    gate = W1Gate(held_plan, model, device)

    workers = max(1, min(4, grant() - 1))
    with ThreadPoolExecutor(workers) as threads, FitThroughput() as throughput, usage.Scope() as scope:
        if bad >= VAL_PATIENCE:
            finish(out, stamp, history, verify_update_counts(opt, ema, params, step), scope, "validation_plateau")
            return
        for epoch in count(start + 1):
            epoch_start = time.monotonic()
            proposals = near_proposals(draws.offsets, train_owners, TRAIN_WIDTH - 1, feed.veto, 20261129 + epoch)
            desc = warm_first(feed.tiles(train_owners, proposals, epoch, validate=False))
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            first_t = time.monotonic()
            begin.record()
            seen, nstep, warm_step = 0, 0, 0
            warm = []
            for tier, n, bufs in prefetch(feed, desc, threads, workers * 2):
                if nstep == min(20, len(desc) // 2):
                    end.record()
                    end.synchronize()
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    first_t = time.monotonic()
                    warm_step = nstep
                if len(bufs) > 1:
                    split_update(bufs, update[tier].batch, tail[tier], opt, ema, params, train_loss)
                else:
                    update[tier](bufs[0])
                seen += n
                nstep += 1
            end.record()
            end.synchronize()
            warm.append((first_t, time.monotonic() - first_t, nstep - warm_step, begin.elapsed_time(end)))
            step += nstep
            counts = verify_update_counts(opt, ema, params, step)
            timing = throughput.packed_report(warm)
            train_s = time.monotonic() - epoch_start
            if seen != len(train_owners):
                raise RuntimeError("incomplete residual fit epoch")

            read_start = time.monotonic()
            with ema.applied(), torch.no_grad():
                evaluation = Evaluation(device)
                for tier, n, bufs in prefetch(val_feed, val_desc, threads, workers * 2):
                    s = val_specs[tier]
                    totals = [torch.zeros((s.owners, s.width), device=device) for _ in range(4)]
                    for buf in bufs:
                        for total, part in zip(totals, assess[tier](buf), strict=True):
                            total.add_(part)
                    evaluation.add(*totals, assess[tier].batch.views, n)
                val = evaluation.report()
                w1 = gate.read()
                # Per-drawing residuals, for stacking on other frozen anchors.
                gate.residual.write_parquet(out / f"w1-200-residual-epoch{epoch}.parquet")
                gated = {"gate": float(model.gate.detach()), "anchor_scale": float(model.anchor_scale())}
                if not math.isfinite(val["val_loss"]) or val["owners"] != len(val_owners):
                    raise RuntimeError("incomplete or nonfinite validation")
                # Select the EMA weights that were read.
                if val["val_loss"] < best:
                    save(out / "selected.pt", {"model": model.state_dict(), "format": FORMAT, "epoch": epoch,
                                                "fit_manifest": stamp})
            bad = bad + 1 if val["val_loss"] >= best - VAL_MIN_GAIN else 0
            best = min(best, val["val_loss"])
            report = {"epoch": epoch, **val, "best_val_loss": best, "plateau_checks": bad, "w1_200": w1,
                      "ema": gated, "training_owners": seen, "steps": nstep, "train_wall_s": train_s,
                      "read_wall_s": time.monotonic() - read_start, "timing": timing}
            history.append(report)
            print(json.dumps(report), flush=True)
            if epoch == 1 and w1["paired"]["delta"] <= 0:
                finish(out, stamp, history, counts, scope, "killed_epoch_one")
                return
            save(saved, {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                         "step": step, "epoch": epoch, "best": best, "bad": bad, "history": history,
                         "fit_manifest": stamp})
            if bad >= VAL_PATIENCE:
                finish(out, stamp, history, counts, scope, "validation_plateau")
                return


def finish(out, stamp, history, updates, scope, endpoint):
    selected, best = out / "selected.pt", out / "best.pt"
    if selected.exists() and not best.exists():
        os.link(selected, best)
    active = [x["timing"] for x in history[1:] or history]
    samples = sum(x["warm_gpu_busy_samples"] for x in active)
    busy = (sum(x["warm_gpu_busy_samples"] * (x["warm_gpu_busy_pct"] or 0.) for x in active) / samples
            if samples else None)
    chosen = torch.load(best, map_location="cpu", weights_only=True)["epoch"] if best.exists() else None
    receipt.write(out / "result.json", {
        "format": FORMAT, "fit_manifest": stamp, "endpoint": endpoint, "selected_epoch": chosen,
        "checkpoint": receipt.file_digest(best) if best.exists() else None, "epochs": history[-1]["epoch"],
        "updates": updates, "history": history, "usage": scope.report(), "warm_gpu_busy_pct": busy,
        "warm_gpu_busy_samples": samples, "warm_gpu_busy_target_met": busy is not None and busy >= V4_MIN_GPU_BUSY_PCT,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drawings", type=Path, required=True)
    parser.add_argument("--acquisitions", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--held-plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit(*(check_unsealed(p) for p in (args.drawings, args.acquisitions, args.anchor, args.held_plan, args.out)))


if __name__ == "__main__":
    main()
