"""Fit the signed V4 final-order residual, resuming from the last committed update."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import batchbuf, receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.c2_next.reader import DecisionHead, PathwayEvidence, decision_loss
from casmi.compile_cache import grant
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled
from casmi.e2s.kpack import COSTS, Costs, RaggedCollator, RaggedShape, pack_instances
from casmi.forward.data import N_PEAK_FEATURES, BatchOverflow
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.specworld.data import check_unsealed
from casmi.specworld.fragment_reader import pool_acquisitions, reciprocal_ranks
from casmi.specworld.training import V4_EPOCH_OWNERS, BucketStep, FitThroughput, training_device
from casmi.training import EMA
from scripts.c2_next.mine import OUTPUT_FORMAT, ROSTER_SHA256, V4
from scripts.c2_next.slate import bank
from scripts.forward_v3.train import verify_update_counts
from scripts.specworld.physics_data import FORWARD_CHECKPOINT
from scripts.specworld.prepare_fragment_reader_acquisitions import open_acquisitions
from scripts.specworld.prepare_fragment_reader_drawings import open_drawings
from scripts.specworld.train_fragment_reader import (
    BASE,
    OWNERS,
    VAL_MIN_GAIN,
    VAL_PATIENCE,
    Feed,
    expand_instances,
    plateau_roles,
    prefetch,
    save,
    scan_peaks,
    split_update,
    warm_first,
)
from scripts.specworld.train_v4_fragment_reader import JoinedFeed

FORMAT = "casmi-c2-next-final-order-v1"
WIDTH = 5
HITS = 20
CHECKPOINT_EVERY = 2000
PROGRESS_SECONDS = 240
DEFAULT_FORWARD = Path("runs/forward/v4-cascade-normuon/ema_fixed.pt")


@dataclass(frozen=True)
class Shape:
    raw: RaggedShape
    owners: int = OWNERS
    width: int = WIDTH

    def layout(self):
        cells = (self.owners, self.width)
        return batchbuf.layout(self.raw.fields() | {
            "cell_right": (np.int32, (self.raw.spectra,)),
            "cell_wrong": (np.int32, (self.raw.spectra,)),
            "valid": (np.bool_, cells),
            "wrong_valid": (np.bool_, cells),
            "positive": (np.bool_, cells),
            "donor_truth": (np.bool_, cells),
            "incumbent": (np.float32, cells),
        })

    def views(self, buffer):
        return batchbuf.views(buffer, self.layout()[0])


def shapes():
    return tuple(
        Shape(RaggedShape.from_caps(dict(zip(COSTS, cap.tolist(), strict=True)), 128, 256, N_PEAK_FEATURES))
        for cap in (BASE, BASE * 2)
    )


def fold_table(root, name, seal):
    path = require_digest(check_unsealed(root / f"{name}.parquet"), seal["outputs"][f"{name}.parquet"])
    return pl.read_parquet(path)


def physical_donors(acqs, members, owners, scans, held, raw_domains):
    """Use the donor's own native scan slots, including its measured CE."""
    qids = owners["qid"].to_numpy()
    right = members.select("qid", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "scan"})
    ordered = np.sort(right["scan"].to_numpy())
    slot = np.searchsorted(ordered, right["scan"].to_numpy())
    if (not np.array_equal(slot, acqs.right_scans)
            or not np.array_equal(right["qid"].to_numpy(), np.repeat(qids, np.diff(acqs.right_offsets)))
            or not right.sort("qid", "scan").equals(scans.filter(role="right").select("qid", "scan").cast(right.schema))):
        raise ValueError("fit right acquisitions differ from the signed raw acquisition bank")
    donor = owners["donor_qid"].fill_null(-1).to_numpy()
    donor_i = np.searchsorted(qids, donor).clip(max=len(qids) - 1)
    allowed = (donor >= 0) & (donor == qids[donor_i]) & (held == held[donor_i])
    eligible = owners.filter(allowed).select("qid", "donor_qid")
    available = (scans.filter(role="wrong").join(eligible, on="qid", how="inner", validate="m:1")
                 .sort("qid", "scan"))
    wrong = np.searchsorted(ordered, available["scan"].to_numpy())
    expect = (right.rename({"qid": "scan_qid"}).join(eligible, left_on="scan_qid", right_on="donor_qid", coalesce=False)
              .select("qid", "scan_qid", "scan").sort("qid", "scan"))
    if not available.select(expect.columns).cast(expect.schema).equals(expect):
        raise ValueError("wrong view changed a donor's complete native acquisitions")
    owner_i = np.searchsorted(qids, available["qid"].to_numpy())
    offsets = np.r_[0, np.cumsum(np.bincount(owner_i, minlength=len(qids)))]
    domains = acqs.spectra.domain_id.copy()
    domains[:len(ordered)] = raw_domains[ordered]
    spectra = replace(acqs.spectra, domain_id=domains)
    return replace(acqs, spectra=spectra, wrong_offsets=offsets, wrong_scans=wrong,
                   donor_qids=np.where(allowed, donor, -1), donor_keys=owners["donor_key"].fill_null("").to_numpy())


def selected_rivals(draws, owners, rivals):
    """Map deduplicated mined rows into the packed drawing offsets."""
    qids = owners["qid"].to_numpy()
    table = pl.DataFrame({
        "qid": np.repeat(qids, np.diff(draws.offsets)), "metric_key": draws.proposal_keys.astype("U14"),
        "bank_row": np.arange(len(draws.proposal_keys)),
    })
    selected = (rivals.select("qid", "metric_key", "incumbent_rank", "margin")
                .join(table, on=["qid", "metric_key"], how="left", validate="1:1")
                .sort("qid", "incumbent_rank")
                .with_columns(slot=pl.int_range(pl.len()).over("qid")))
    if selected["bank_row"].null_count() or (selected["slot"] >= WIDTH - 1).any():
        raise ValueError("a mined rival is absent from the signed compact bank or exceeds width")
    pos = np.searchsorted(qids, selected["qid"].to_numpy())
    cell = selected["slot"].to_numpy()
    proposals = np.full((len(owners), WIDTH - 1), -1, np.int64)
    margin = np.zeros((len(owners), WIDTH), np.float32)
    proposals[pos, cell] = selected["bank_row"].to_numpy()
    margin[pos, cell + 1] = selected["margin"].to_numpy()
    if not np.array_equal((proposals >= 0).sum(1), owners["rival_count"].to_numpy()):
        raise ValueError("mined coverage differs from the owner receipt")
    return proposals, margin


class FinalFeed(Feed):
    """Compact native tiles over fixed hard negatives and full physical donor acquisitions."""

    def __init__(self, draws, acqs, owners, held, rivals, specs):
        self.draws, self.acqs, self.held, self.specs, self.base = draws, acqs, held, specs, BASE
        self.proposals, self.margin = selected_rivals(draws, owners, rivals)
        keys = draws.proposal_keys.astype("U14")
        donor = acqs.donor_keys.astype("U14")
        self.donor_truth = np.column_stack((
            (owners["truth_key"].to_numpy() == donor),
            (self.proposals >= 0) & (keys[np.maximum(self.proposals, 0)] == donor[:, None]),
        ))
        self.wrong = acqs.donor_qids >= 0
        # Keep donor-positive cells for the crossed objective. The shared
        # collator would otherwise omit a row with the donor truth key.
        self.codes = (np.zeros(len(owners), np.int64), np.zeros(len(keys), np.int64), np.ones(len(owners), np.int64))
        self.empty = np.empty(0, np.int64)
        self.collators = tuple(RaggedCollator(draws.store, acqs.spectra, spec.raw) for spec in specs)
        self.layouts = tuple(spec.layout() for spec in specs)

    def epoch(self, visit, *, validate=False):
        rows = np.flatnonzero((self.held == validate) & (self.proposals[:, 0] >= 0))
        tiles = self.tiles(rows, self.proposals[rows], visit, validate=validate)
        return tiles if validate else warm_first(tiles)

    def stage(self, desc):
        tier, owners, proposals, _, wrong = desc
        d, a = self.draws, self.acqs
        instances = expand_instances(
            owners, proposals, self.wrong[owners] & wrong, d.truth_rows, d.proposal_rows,
            a.right_offsets, a.right_scans, a.wrong_offsets, a.wrong_scans, *self.codes, self.empty, self.empty,
            self.specs[tier].width,
        )
        self.collators[tier].read_ahead(*instances[:2])
        return desc, instances

    def collate(self, staged, pin):
        desc, (mol, scans, cells, is_wrong, valid, wrong_valid, _) = staged
        tier, owners, _, oversized, _ = desc
        shape = self.specs[tier]
        count = len(owners)
        layout, size = self.layouts[tier]
        collate = self.collators[tier]

        def pack(lo, hi):
            buf = torch.empty(size, dtype=torch.uint8, pin_memory=pin)
            host = buf.numpy()
            collate(mol[lo:hi], scans[lo:hi], out=host)
            views = batchbuf.views(host, layout)
            for name, values in (("valid", valid), ("wrong_valid", wrong_valid), ("positive", valid[:, :1] &
                                  (np.arange(shape.width)[None, :] == 0)), ("donor_truth", self.donor_truth[owners]),
                                 ("incumbent", self.margin[owners])):
                views[name][:count] = values
                views[name][count:] = 0
            invalid = shape.owners * shape.width
            for name, select in (("cell_right", ~is_wrong[lo:hi]), ("cell_wrong", is_wrong[lo:hi])):
                views[name][:hi - lo] = np.where(select, cells[lo:hi], invalid)
                views[name][hi - lo:] = invalid
            return buf

        if not oversized:
            try:
                return tier, count, (pack(0, len(mol)),)
            except BatchOverflow as exc:
                if str(exc) not in ("token rows", "fragment slots"):
                    raise
        ends = pack_instances(Costs.of(self.draws.store, self.acqs.spectra, mol, scans), shape.raw)
        return tier, count, tuple(pack(lo, hi) for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True))


def open_feed(data, root, specs):
    v4 = check_unsealed(data / V4 / "manifest.json")
    corpus = json.loads(v4.read_text())
    source = require_digest(check_unsealed(v4.with_name("members.parquet")), corpus["outputs"]["members.parquet"])
    members = pl.read_parquet(source, columns=["mol_id", "spectra"]).rename({"mol_id": "qid"}).cast({"qid": pl.Int64})
    feeds, stamps, roster_owners = [], [], 0
    held_keys, raw_domains, raw_meta = None, None, None
    for fold in range(4):
        folder = check_unsealed(root / f"fold-{fold}")
        stamp = folder / "manifest.json"
        seal = json.loads(stamp.read_text())
        if (seal["format"] != OUTPUT_FORMAT or seal["fold"] != fold
                or seal["roster_root"]["sha256"] != ROSTER_SHA256
                or seal["roster"]["v4"] != receipt.file_digest(v4)):
            raise ValueError("fit requires every fold of the signed, mined V4 roster")
        owners = fold_table(folder, "owners", seal).sort("qid")
        rivals = fold_table(folder, "rivals", seal)
        scans = fold_table(folder, "scans", seal)
        home = bank(data, fold)
        draws = open_drawings(home / "drawings", fold=fold)
        acqs = open_acquisitions(home / "acquisitions", fold=fold)
        if not np.array_equal(owners["qid"].to_numpy(), draws.qids) or not np.array_equal(acqs.qids, draws.qids):
            raise ValueError("mined rows must match the complete signed fold")
        held = plateau_roles(owners["component_key"].to_numpy()) if fold == 0 else np.zeros(len(owners), bool)
        if fold == 0:
            held_keys = owners.filter(held)["truth_key"]
        if rivals.filter(pl.col("metric_key").is_in(held_keys.implode())).join(
                owners.filter(~held).select("qid"), on="qid", how="semi").height:
            raise ValueError("a training rival addresses a held selection key")
        physical = owners.select("qid").join(members, on="qid", how="left", validate="1:1", maintain_order="left")
        meta = check_unsealed(Path(seal["physical"]["raw"]) / "meta.parquet")
        if not receipt.matches_file_identity(meta, seal["physical"]["physical"]["meta.parquet"]):
            raise ValueError("the signed Forward domain metadata changed")
        if raw_domains is None:
            raw_domains = pl.read_parquet(meta, columns=["domain_id"])["domain_id"].to_numpy()
            raw_meta = meta
        elif meta != raw_meta:
            raise ValueError("V4 folds use different raw domain sources")
        acqs = physical_donors(acqs, physical, owners, scans, held, raw_domains)
        feeds.append(FinalFeed(draws, acqs, owners, held, rivals, specs))
        stamps.append({"mined": receipt.file_digest(stamp), "drawings": draws.binding, "raw_bank": acqs.binding})
        roster_owners += len(owners)
    if roster_owners != V4_EPOCH_OWNERS:
        raise ValueError("fit did not enumerate all signed V4 owners")
    return JoinedFeed(feeds), stamps


def input_census(data, mined, out):
    """Count the epoch's actual physical work without allocating a model."""
    with usage.Scope() as scope:
        joined, binding = open_feed(data, mined, shapes())
        folds = []
        for fold, feed in enumerate(joined.feeds):
            count = (feed.proposals >= 0).sum(1)
            train = ~feed.held & (count > 0)
            candidates = (1 + count)[train]
            acqs = feed.acqs
            right = np.diff(acqs.right_offsets)[train]
            wrong = np.diff(acqs.wrong_offsets)[train]
            right_peaks = scan_peaks(acqs.right_offsets, acqs.right_scans, acqs.spectra)[train]
            wrong_peaks = scan_peaks(acqs.wrong_offsets, acqs.wrong_scans, acqs.spectra)[train]
            folds.append({
                "fold": fold, "owners": len(count), "training_owners": int(train.sum()),
                "validation_owners": int((feed.held & (count > 0)).sum()), "updates": len(feed.epoch(1)),
                "right_instances": int(candidates @ right), "wrong_instances": int(candidates @ wrong),
                "candidate_peaks": int(candidates @ (right_peaks + wrong_peaks)),
            })
        report = {"format": FORMAT, "mined": binding, "folds": folds, "usage": scope.report()}
        out.mkdir(parents=True, exist_ok=False)
        receipt.write(out / "input-census.json", report)
        print(json.dumps(report), flush=True)

def open_forward(path, device):
    stamp = receipt.file_digest(check_unsealed(path))
    if stamp["sha256"] != FORWARD_CHECKPOINT:
        raise ValueError("expected the zero-exposure Forward-v4.0 model")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    forward = ForwardModel(ForwardConfig(**saved["config"]["model"]))
    forward.load_state_dict(saved["weights"], strict=True)
    return PathwayEvidence(forward.to(device)), stamp


def cell_scores(evidence, head, spec, views):
    delta = head(*evidence(views, spec.raw, HITS))
    size = spec.width * spec.owners
    return tuple(pool_acquisitions(delta, views[name], size).reshape(spec.owners, spec.width)
                 for name in ("cell_right", "cell_wrong"))


def fit_loss(right, wrong, views):
    return decision_loss(right, wrong, views["incumbent"], views["positive"], views["valid"],
                         views["wrong_valid"], views["donor_truth"])


def objective(score, views):
    loss = fit_loss(*score(views), views)
    return loss, loss.detach().reshape(1)


def validate(head, ema, steps, feed, pool, depth):
    device = next(head.parameters()).device
    result = torch.zeros(3, device=device)
    with ema.applied(), torch.no_grad():
        for tier, _, buffers in prefetch(feed, feed.epoch(0, validate=True), pool, depth):
            step = steps[tier]
            right = None
            for buffer in buffers:
                value = step(buffer)
                right = value.clone() if right is None else right + value
            fields = step.batch.views
            anchor, truth, valid = (fields[name] for name in ("incumbent", "positive", "valid"))
            score = anchor + right
            rr, competitive = reciprocal_ranks(score, truth, valid)
            loss = fit_loss(right, torch.zeros_like(right), fields)
            result += torch.stack((loss * competitive.sum(), rr.sum(), competitive.sum()))
    loss, rr, terms = result.tolist()
    if not terms or not math.isfinite(loss):
        raise ValueError("held selection has no finite competitive rows")
    return loss / terms, rr / terms, int(terms)


def log(event, **values):
    print(json.dumps({"event": event, **values}), flush=True)


def fit(data, mined, forward_path, out, *, profile_steps=None, soft_seconds=None):
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("final-order fit requires mlq and gpuscope")
    out.mkdir(parents=True, exist_ok=True)
    last, end = out / "last.pt", out / "result.json"
    if end.exists() or profile_steps and last.exists():
        raise FileExistsError(out)
    specs = shapes()
    log("open_inputs")
    joined, parts = open_feed(data, mined, specs)
    device = training_device()
    evidence, source = open_forward(forward_path, device)
    binding = {"folds": parts, "forward": source, "code": receipt.file_digest(Path(__file__)),
               "reader": receipt.file_digest(Path(DecisionHead.forward.__code__.co_filename))}
    torch.manual_seed(29)
    head = DecisionHead().to(device)
    params = list(head.parameters())
    opt = torch.optim.AdamW(params, lr=torch.tensor(3e-4, device=device), fused=True, capturable=True)
    ema = EMA(params, decay=.99, fused=True)
    step, start_epoch, cursor, best, stale, history = 0, 1, 0, math.inf, 0, []
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if state["binding"] != binding:
            raise ValueError("fit inputs or objective changed since last checkpoint")
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["optimizer"])
        ema.load_state_dict(state["ema"])
        step, start_epoch, cursor, best, stale, history = (state[k] for k in (
            "step", "epoch", "cursor", "best", "stale", "history",
        ))

    pool_handle = torch.cuda.graph_pool_handle()
    update, assess, remainder = [], [], []
    for spec in specs:
        score = compiled(lambda views, spec=spec: cell_scores(evidence, head, spec, views), variants=3, fullgraph=True)
        def loss(views, score=score):
            return objective(score, views)

        update.append(BucketStep(StaticBatch(spec, device), loss, opt, torch.empty(1, device=device), clip=1.,
                                 ema=ema, pool=lambda: pool_handle))
        assess.append(GraphedForward(head, lambda views, score=score: score(views)[0], StaticBatch(spec, device),
                                    torch.bfloat16, pool=lambda: pool_handle))
        remainder.append(score)

    def checkpoint(epoch, at):
        verify_update_counts(opt, ema, params, step)
        save(last, {"head": head.state_dict(), "optimizer": opt.state_dict(), "ema": ema.state_dict(),
                    "step": step, "epoch": epoch, "cursor": at, "best": best, "stale": stale,
                    "history": history, "binding": binding})

    stop = False

    def request_yield(_signal, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGUSR1, request_yield)
    workers = max(1, min(4, grant() - 1))
    started = time.monotonic()
    progress = started
    competitive = sum(int(((f.proposals[:, 0] >= 0) & ~f.held).sum()) for f in joined.feeds)
    log("fit_start", updates=step, complete_v4_roster=V4_EPOCH_OWNERS, train_competitive_owners=competitive)
    with ThreadPoolExecutor(workers) as threads, FitThroughput() as timing, usage.Scope() as scope:
        def finish_fit():
            selected = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
            expected = min(history, key=lambda value: value["held_loss"])["epoch"]
            if selected["epoch"] != expected or selected["binding"] != binding:
                raise ValueError("plateau-selected weights do not match the committed validation history")
            receipt.write(end, {"format": FORMAT, "endpoint": "validation_plateau", "binding": binding,
                                "checkpoint": receipt.file_digest(out / "best.pt"), "history": history,
                                "usage": scope.report()})

        if stale >= VAL_PATIENCE:
            finish_fit()
            return 0
        for epoch in count(start_epoch):
            offset = cursor if epoch == start_epoch else 0
            plan = list(joined.epoch(epoch))
            if not 0 <= offset < len(plan):
                raise ValueError("resume cursor is outside the deterministic epoch")
            parts = plan[offset:]
            if profile_steps:
                parts = parts[:profile_steps]
            run_start = time.monotonic()
            begin, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            warm_start = run_start
            begin.record()
            for i, (tier, _, buffers) in enumerate(prefetch(joined, parts, threads, workers * 2), offset + 1):
                if i - offset == 33:
                    torch.cuda.synchronize()
                    warm_start = time.monotonic()
                    begin.record()
                if len(buffers) == 1:
                    update[tier](buffers[0])
                else:
                    split_update(buffers, update[tier].batch, remainder[tier], opt, ema, params, fit_loss)
                step += 1
                now = time.monotonic()
                if now - progress >= PROGRESS_SECONDS:
                    log("fit_progress", epoch=epoch, cursor=i, updates=step, epoch_updates=len(plan))
                    progress = now
                if not profile_steps and i < len(plan) and step % CHECKPOINT_EVERY == 0:
                    checkpoint(epoch, i)
                if stop or (soft_seconds and now - started >= soft_seconds):
                    if not profile_steps and i < len(plan):
                        checkpoint(epoch, i)
                        return 75
                    stop = True
            finish.record()
            finish.synchronize()
            completed = len(parts)
            warm = completed - 32 if completed > 32 else completed
            elapsed = time.monotonic() - warm_start
            timing_row = timing.packed_report([(warm_start, elapsed, warm, begin.elapsed_time(finish))])
            if profile_steps:
                receipt.write(out / "profile.json", {
                    "format": FORMAT, "binding": binding, "profile_updates": step, "epoch_updates": len(plan),
                    "projected_warm_epoch_s": elapsed / warm * len(plan), "timing": timing_row, "usage": scope.report(),
                })
                return 0
            held_loss, mrr, n = validate(head, ema, assess, joined.feeds[0], threads, workers * 2)
            stale = stale + 1 if held_loss >= best - VAL_MIN_GAIN else 0
            if held_loss < best:
                best = held_loss
                with ema.applied():
                    save(out / "best.pt", {"head": head.state_dict(), "binding": binding, "format": FORMAT, "epoch": epoch})
            history.append({"epoch": epoch, "updates": step, "held_loss": held_loss, "held_mrr": mrr,
                            "held_owners": n, "stale": stale, "wall_s": time.monotonic() - run_start,
                            "timing": timing_row})
            log("epoch", **history[-1])
            checkpoint(epoch + 1, 0)
            if stale >= VAL_PATIENCE:
                finish_fit()
                return 0
            if stop:
                return 75


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--mined", required=True, type=Path)
    parser.add_argument("--forward", default=DEFAULT_FORWARD, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--input-census", action="store_true")
    phase.add_argument("--profile-steps", type=int)
    parser.add_argument("--soft-seconds", type=float)
    args = parser.parse_args()
    if args.profile_steps is not None and args.profile_steps < 64:
        parser.error("use at least 64 real tiles for a representative warm profile")
    if args.input_census:
        return input_census(*(check_unsealed(path) for path in (args.data, args.mined, args.out)))
    return fit(*(check_unsealed(path) for path in (args.data, args.mined, args.forward, args.out)),
               profile_steps=args.profile_steps, soft_seconds=args.soft_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
