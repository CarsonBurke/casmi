"""Fit the Arm A reader to a plateau on the sealed three-source V4 fold 0."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import count, islice
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi import batchbuf, receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.cache import random_access, read_ahead
from casmi.compile_cache import grant
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled
from casmi.e2s.kpack import COSTS, Costs, RaggedCollator, RaggedShape, _copy_rows, pack_instances
from casmi.forward.data import N_PEAK_FEATURES, BatchOverflow
from casmi.specworld.data import check_unsealed
from casmi.specworld.fragment_reader import (
    FragmentReader,
    listwise_loss,
    mine_candidates,
    pool_acquisitions,
    reciprocal_ranks,
)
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
from scripts.specworld.profile_fragment_reader import ProfileShape, objective, reader_config

WIDTH = 7
OWNERS = 48
# Tiles whose records are being read into the page cache ahead of collation.
AHEAD = 16
LIMITS = (1, 1, 1)
FORMAT = "casmi-specreader-frag-quarter-v1"
ROOT = Path("data/tmp/ranker_union_20261128/family-routes")
# The measured mixed tile sets the common allocation. The heavy allocation
# handles single-owner tails and ordinary tiles always use the common one.
BASE = np.array([160, 4096, 65536, 4096, 36864, 131072,
                 384, 43008, 1792, 303104, 655360, 245760, 1966080])
UNBOUNDED = np.iinfo(np.int64).max // 4
VAL_MIN_GAIN = 0.001
VAL_PATIENCE = 3


def plateau_roles(components, target=1200):
    """Reserve complete signed closure components using a stable pre-fit order."""
    groups, inverse, counts = np.unique(components, return_inverse=True, return_counts=True)
    order = sorted(range(len(groups)), key=lambda i: hashlib.sha256(str(groups[i]).encode()).digest())
    held = np.zeros(len(groups), bool)
    remaining = target
    for i in order:
        if counts[i] <= remaining:
            held[i] = True
            remaining -= counts[i]
        if not remaining:
            break
    if remaining:
        raise ValueError("cannot fill the registered component-closed validation target")
    return held[inverse]


@njit(cache=True, nogil=True)
def auditions(offsets, flags, visit, owner, veto):
    """Two cyclic challengers per source, deduplicated in canonical key order."""
    out = np.full((len(owner), WIDTH - 1), -1, np.int64)
    for i, q in enumerate(owner):
        lo, hi = offsets[q], offsets[q + 1]
        cell = 0
        for bit in (1, 2, 4):
            count = 0
            for j in range(lo, hi):
                if flags[j] & bit and not veto[j]:
                    count += 1
            if count == 0:
                continue
            first = (2 * visit + q) % count
            second = (first + 1) % count
            index = 0
            for j in range(lo, hi):
                if flags[j] & bit and not veto[j]:
                    if index in (first, second) and j not in out[i, :cell]:
                        out[i, cell] = j
                        cell += 1
                    index += 1
        out[i, :cell] = np.sort(out[i, :cell])
    return out


@njit(cache=True, nogil=True)
def expand_instances(owners, proposals, wrong_ok, truth_rows, proposal_rows, right_off, right_scans,
                     wrong_off, wrong_scans, owner_code, proposal_code, donor_code, offsets, owner_off, width):
    """Every (drawing, acquisition) instance of a tile in owner, candidate, right-then-wrong order.

    A candidate receives the owner's swapped acquisitions only when its key differs from the donor's.
    `anchor_at` locates each instance in a per-(owner, candidate, slot) table laid out from `owner_off`: candidates
    in bank order with the truth first, each holding its right then wrong slots (unused when `owner_off` is empty).
    """
    n = len(owners)
    anchored = len(owner_off) > 0
    valid = np.zeros((n, width), np.bool_)
    wrong_valid = np.zeros((n, width), np.bool_)
    total = 0
    for i in range(n):
        q = owners[i]
        r = right_off[q + 1] - right_off[q]
        k = wrong_off[q + 1] - wrong_off[q] if wrong_ok[i] else 0
        valid[i, 0] = True
        wrong_valid[i, 0] = k > 0 and owner_code[q] != donor_code[q]
        total += r + (k if wrong_valid[i, 0] else 0)
        for c in range(proposals.shape[1]):
            j = proposals[i, c]
            if j < 0:
                continue
            valid[i, c + 1] = True
            wrong_valid[i, c + 1] = k > 0 and proposal_code[j] != donor_code[q]
            total += r + (k if wrong_valid[i, c + 1] else 0)
    mol = np.empty(total, np.int64)
    scans = np.empty(total, np.int64)
    cells = np.empty(total, np.int64)
    is_wrong = np.empty(total, np.bool_)
    anchor_at = np.full(total, -1, np.int64)
    at = 0
    for i in range(n):
        q = owners[i]
        r = right_off[q + 1] - right_off[q]
        stride = r + wrong_off[q + 1] - wrong_off[q]
        cell = 0
        for c in range(proposals.shape[1] + 1):
            if c and proposals[i, c - 1] < 0:
                continue
            row = truth_rows[q] if c == 0 else proposal_rows[proposals[i, c - 1]]
            base = (owner_off[q] + stride * (0 if c == 0 else proposals[i, c - 1] - offsets[q] + 1)) if anchored else 0
            for s in range(right_off[q], right_off[q + 1]):
                mol[at], scans[at], cells[at], is_wrong[at] = row, right_scans[s], i * width + cell, False
                if anchored:
                    anchor_at[at] = base + s - right_off[q]
                at += 1
            if wrong_valid[i, cell]:
                for s in range(wrong_off[q], wrong_off[q + 1]):
                    mol[at], scans[at], cells[at], is_wrong[at] = row, wrong_scans[s], i * width + cell, True
                    if anchored:
                        anchor_at[at] = base + r + s - wrong_off[q]
                    at += 1
            cell += 1
    return mol, scans, cells, is_wrong, valid, wrong_valid, anchor_at


def scan_peaks(offsets, scans, spectra):
    lens = spectra.off[scans + 1] - spectra.off[scans]
    prefix = np.r_[0, np.cumsum(lens, dtype=np.int64)]
    return np.diff(prefix[offsets])


def owner_costs(draws, acqs, owners, candidates, wrong):
    valid = candidates >= 0
    safe = np.maximum(candidates, 0)
    rows = np.column_stack((draws.truth_rows[owners], draws.proposal_rows[safe]))
    real = np.column_stack((np.ones(len(rows), bool), valid))
    count = real.sum(axis=1)
    atom, frag, bond, formulas = [
        (off[rows + 1] - off[rows]) * real
        for off in (draws.store.atom_off, draws.store.frag_off, draws.store.bond_off, draws.store.formula_off)
    ]
    right_n, wp = np.diff(acqs.right_offsets)[owners], np.diff(acqs.wrong_offsets)[owners] * wrong
    right_pk = scan_peaks(acqs.right_offsets, acqs.right_scans, acqs.spectra)[owners]
    wrong_pk = scan_peaks(acqs.wrong_offsets, acqs.wrong_scans, acqs.spectra)[owners] * wrong
    # Counts may overestimate when a drawing is repeated or a donor is a
    # candidate. The native collator determines exactly which rows are live.
    scans, peaks = right_n + wp, right_pk + wrong_pk
    return np.column_stack((
        count, (atom + real).sum(1), frag.sum(1), bond.sum(1), formulas.sum(1),
        np.square(atom).sum(1), scans, peaks, scans * count,
        formulas.sum(1) * scans, frag.sum(1) * scans, peaks * count, np.zeros(len(rows), np.int64),
    ))


@njit(cache=True, nogil=True)
def pack_owners(cost, cap, owners=OWNERS):
    """Greedily place whole owner groups, whose costs are additive upper bounds."""
    ends = np.empty(len(cost), np.int64)
    n, start = 0, 0
    used = np.zeros(len(cap), np.int64)
    for i in range(len(cost)):
        if i > start and (i - start == owners or np.any(used + cost[i] > cap)):
            ends[n] = i
            n += 1
            start = i
            used[:] = 0
        used += cost[i]
    if len(cost):
        ends[n] = len(cost)
        n += 1
    return ends[:n]


def shapes():
    return tuple(
        ProfileShape(RaggedShape.from_caps(dict(zip(COSTS, cap.tolist(), strict=True)), 128, 256, N_PEAK_FEATURES),
                     OWNERS, WIDTH, 1, int(cap[-1]), with_source_flags=True)
        for cap in (BASE, BASE * 2)
    )


def warm_first(shuffled):
    """Capture each common graph before the timed window. Tail batches use the independent exact two-pass
    gradient."""
    warm, rest = [], []
    count = [0, 0]
    tail = False
    for part in shuffled:
        tier, _, _, oversized, _ = part
        if not oversized and count[tier] < 3:
            count[tier] += 1
            warm.append(part)
        elif oversized and not tail:
            tail = True
            warm.append(part)
        else:
            rest.append(part)
    return warm + rest


class Feed:
    """Whole-owner tiles. `specs` are the common and heavy tiers, packed under `base` and twice `base`.

    With `anchor` (a per-(owner, candidate, slot) table, `anchor_fragment_reader`), every instance carries its anchor
    term in the tier's `anchor` view. A `scoring` feed only evaluates, so its wrong lane uses every signed donor.
    """

    def __init__(self, draws, acqs, key, held, specs, *, base=BASE, anchor=None, scoring=False):
        self.draws, self.acqs, self.keys, self.held = draws, acqs, key, held
        self.base, self.anchor = np.asarray(base, np.int64), anchor
        if anchor is not None and not all(s.anchored for s in specs):
            raise ValueError("an anchored feed needs anchored tile shapes")
        self.owner_off = np.empty(0, np.int64)
        if anchor is not None:
            stride = np.diff(acqs.right_offsets) + np.diff(acqs.wrong_offsets)
            self.owner_off = np.r_[0, np.cumsum(stride * (np.diff(draws.offsets) + 1), dtype=np.int64)]
            if len(anchor) != self.owner_off[-1]:
                raise ValueError("the anchor table does not cover the banks")
        self.proposal_keys = draws.proposal_keys.astype(key.dtype)
        self.donor_keys = acqs.donor_keys.astype(key.dtype)
        self.specs = specs
        self.collators = tuple(RaggedCollator(draws.store, acqs.spectra, s.raw) for s in specs)
        self.layouts = tuple(s.layout() for s in specs)
        donor_i = np.searchsorted(draws.qids, np.maximum(acqs.donor_qids, 0)).clip(max=len(draws.qids) - 1)
        matched = acqs.donor_qids >= 0
        if not np.array_equal(draws.qids[donor_i[matched]], acqs.donor_qids[matched]):
            raise ValueError("wrong-spectrum donor leaves the signed fold")
        # A fit never reads a held owner's spectra as a donor. A scoring-only feed may read any signed donor.
        self.wrong = matched if scoring else matched & (held == held[donor_i])
        self.veto = np.isin(self.proposal_keys, key[held])
        _, codes = np.unique(np.concatenate((key, self.proposal_keys, self.donor_keys)), return_inverse=True)
        self.owner_code, self.proposal_code, self.donor_code = np.split(
            codes.astype(np.int64), np.cumsum((len(key), len(self.proposal_keys))))
        random_access(acqs.annotations)

    def epoch(self, visit, *, validate=False):
        owners = np.flatnonzero(self.held == validate)
        veto = np.zeros_like(self.veto) if validate else self.veto
        proposals = auditions(self.draws.offsets, self.draws.flags, 0 if validate else visit, owners, veto)
        shuffled = self.tiles(owners, proposals, visit, validate=validate)
        return shuffled if validate else warm_first(shuffled)

    def tiles(self, owners, proposals, visit, *, validate, wrong=None):
        """Whole-owner tiles of `owners` auditioning `proposals`. The wrong-spectrum lane is kept when `wrong`
        (default: not `validate`); the descriptor's last field records it."""
        wrong = not validate if wrong is None else wrong
        cost = owner_costs(self.draws, self.acqs, owners, proposals, self.wrong[owners] & wrong)
        burden = np.max(cost[:, :-1] / self.base[:-1], axis=1)
        # Sort by packing burden within mixed owner blocks, then mix the
        # resulting whole tiles once. Deterministic randomization is by visit.
        rng = np.random.default_rng(20261128 + visit)
        blocks = np.array_split(rng.permutation(len(owners)), max(1, math.ceil(len(owners) / 2048)))
        result = []
        for block in blocks:
            block = block[np.argsort(burden[block], kind="stable")]
            for tier, members in enumerate((block[burden[block] <= 1], block[burden[block] > 1])):
                if not len(members):
                    continue
                cap = self.base * (tier + 1)
                ends = pack_owners(cost[members], cap, self.specs[tier].owners)
                for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True):
                    rows = members[lo:hi]
                    result.append((tier, owners[rows], proposals[rows], bool(np.any(cost[rows] > cap)), wrong))
        return [result[i] for i in rng.permutation(len(result))]

    def stage(self, desc):
        """Expand a tile's instances and start reading every record it will copy."""
        tier, owners, proposals, _, wrong = desc
        d, a = self.draws, self.acqs
        wrong_ok = self.wrong[owners] & wrong
        instances = expand_instances(
            owners, proposals, wrong_ok, d.truth_rows, d.proposal_rows, a.right_offsets, a.right_scans,
            a.wrong_offsets, a.wrong_scans, self.owner_code, self.proposal_code, self.donor_code,
            d.offsets if self.anchor is not None else self.owner_off, self.owner_off, self.specs[tier].width,
        )
        mol, scans = instances[:2]
        self.collators[tier].read_ahead(mol, scans)
        ids = np.unique(scans)
        read_ahead(a.annotations, a.spectra.off[ids], a.spectra.off[ids + 1])
        return desc, instances

    def collate(self, staged, pin):
        desc, (mol, scans, cells, is_wrong, valid_n, wrong_n, anchor_at) = staged
        tier, owners, proposals, oversized, _ = desc
        d, a, s = self.draws, self.acqs, self.specs[tier]
        n = len(owners)
        valid = np.zeros((s.owners, s.width), bool)
        wrong_valid = np.zeros_like(valid)
        flags = np.zeros((s.owners, s.width), np.uint8)
        valid[:n], wrong_valid[:n] = valid_n, wrong_n
        flags[:n, 1:1 + proposals.shape[1]] = np.where(proposals >= 0, d.flags[np.maximum(proposals, 0)], 0)

        def pack(lo, hi):
            layout, size = self.layouts[tier]
            buf = torch.empty(size, dtype=torch.uint8, pin_memory=pin)
            host = buf.numpy()
            self.collators[tier](mol[lo:hi], scans[lo:hi], out=host)
            views = batchbuf.views(host, layout)
            ids = np.unique(scans[lo:hi])
            out = views["annotations"]
            _copy_rows(out.reshape(-1), np.asarray(a.annotations).reshape(-1), a.spectra.off, ids, out.shape[1])
            views["valid"][:] = valid
            views["positive"][:] = False
            views["positive"][:n, 0] = True
            views["wrong_valid"][:] = wrong_valid
            views["source_flags"][:] = flags
            for direction, mask in (("right", ~is_wrong[lo:hi]), ("wrong", is_wrong[lo:hi])):
                dst = views[f"cell_{direction}"]
                dst[:] = s.owners * s.width
                dst[:hi - lo] = np.where(mask, cells[lo:hi], s.owners * s.width)
            if self.anchor is not None:
                views["anchor"][:] = 0.
                views["anchor"][:hi - lo] = self.anchor[anchor_at[lo:hi]]
            return buf

        if not oversized:
            try:
                return tier, n, (pack(0, len(mol)),)
            except BatchOverflow as exc:
                if str(exc) not in ("token rows", "fragment slots"):
                    raise
        ends = pack_instances(Costs.of(d.store, a.spectra, mol, scans), s.raw)
        return tier, n, tuple(pack(lo, hi) for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True))


def prefetch(feed, descriptors, pool, depth, ahead=AHEAD):
    """Collate `depth` tiles ahead on `pool`, with their reads issued `ahead` tiles before that."""
    source = iter(descriptors)
    reading = deque(pool.submit(feed.stage, d) for d in islice(source, depth + ahead))
    waiting = deque()

    def advance():
        waiting.append(pool.submit(lambda f: feed.collate(f.result(), True), reading.popleft()))
        desc = next(source, None)
        if desc is not None:
            reading.append(pool.submit(feed.stage, desc))

    while reading and len(waiting) < depth:
        advance()
    while waiting:
        ready = waiting.popleft().result()
        if reading:
            advance()
        yield ready


def scores(model, s, views):
    score, count = model(views, s.raw, views["annotations"], hits=s.hits, window_capacity=s.windows)
    torch._assert_async((count["edge_overflow"] == 0) & (count["hit_overflow"] == 0),
                        "quarter reader native matching capacity overflow")
    return tuple(pool_acquisitions(score, views[f"cell_{direction}"], OWNERS * WIDTH).reshape(OWNERS, WIDTH)
                 for direction in ("right", "wrong"))


def standalone_loss(right, wrong, views, train):
    valid, truth = views["valid"], views["positive"]
    if train:
        valid = mine_candidates(right, truth, valid, views["source_flags"], LIMITS)
        return listwise_loss(right, truth, valid, wrong=wrong, wrong_valid=views["wrong_valid"])
    return listwise_loss(right, truth, valid)


def split_update(buffers, batch, score, optimizer, ema, p, loss_fn=None):
    """Exact two-pass derivative of the summed-acquisition loss for a tail owner."""
    loss_fn = loss_fn or (lambda right, wrong, views: standalone_loss(right, wrong, views, True))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        prov = []
        for buf in buffers:
            batch.load(buf)
            prov.append(score(batch.views))
        right, wrong = (torch.stack(x).sum(0) for x in zip(*prov, strict=True))
    right.requires_grad_()
    wrong.requires_grad_()
    loss = loss_fn(right, wrong, batch.views)
    weight = torch.autograd.grad(loss, (right, wrong))
    optimizer.zero_grad(set_to_none=True)
    # Backward may still read its input views while the next buffer loads;
    # StaticBatch orders the device overwrite after the current stream.
    for buf in buffers:
        batch.load(buf)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            part = score(batch.views)
        torch.autograd.backward(part, weight)
    torch.nn.utils.clip_grad_norm_(p, 1., foreach=True)
    optimizer.step()
    ema.update()


def save(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def finish(out, binding, history, updates, scope):
    """Bind the selected weights and throughput in the plateau receipt."""
    selected, best = out / "selected.pt", out / "best.pt"
    if not best.exists():
        os.link(selected, best)
    elif not best.samefile(selected):
        raise ValueError("quarter endpoint differs from the registered plateau selection")
    warm_bag = history[1:] or history
    active = [x["timing"] for x in warm_bag]
    samples = sum(x["warm_gpu_busy_samples"] for x in active)
    busy = (sum(x["warm_gpu_busy_samples"] * (x["warm_gpu_busy_pct"] or 0.) for x in active) / samples
            if samples else None)
    receipt.write(out / "result.json", {
        "format": FORMAT, "fit_manifest": binding, "checkpoint": receipt.file_digest(best),
        "epochs": history[-1]["epoch"], "endpoint": "validation_plateau", "quarter_data": True,
        "updates": updates, "history": history, "usage": scope.report(),
        "warm_gpu_busy_pct": busy, "warm_gpu_busy_samples": samples,
        "warm_gpu_busy_target_met": busy is not None and busy >= V4_MIN_GPU_BUSY_PCT,
    })


def prepare_binding(drawings, acquisitions, out, draws, acqs):
    path = require_digest(check_unsealed(ROOT / "keys.parquet"),
                          json.loads(check_unsealed(ROOT / "manifest.json").read_text())["outputs"]["keys.parquet"])
    roles = pl.read_parquet(path).filter(pl.col("fold") == 0).sort("qid")
    if (len(roles) != 60941 or not np.array_equal(draws.qids, roles["qid"].to_numpy())
            or not np.array_equal(acqs.qids, draws.qids)):
        raise ValueError("quarter trainer needs the complete signed fold 0 roster")
    held = plateau_roles(roles["component_key"].to_numpy())
    keys = roles["metric_key"].to_numpy().astype("U14")
    stamp = {
        "format": FORMAT, "fold": 0, "owners": len(roles), "selection_owners": int(held.sum()),
        "held_components": roles.filter(held)["component_key"].unique().sort().to_list(),
        "drawings": receipt.file_digest(drawings / "manifest.json"),
        "acquisitions": receipt.file_digest(acquisitions / "manifest.json"),
        "roles": receipt.file_digest(path), "code": receipt.file_digest(Path(__file__)),
        "shapes": [asdict(s) for s in shapes()], "mining": LIMITS, "patience": VAL_PATIENCE,
        "min_gain": VAL_MIN_GAIN,
    }
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(stamp)):
            raise ValueError("cannot resume with different signed fit inputs")
    else:
        receipt.write(path, stamp)
    return keys, held, receipt.file_digest(path)


def require_live_profile(path, binding):
    report = json.loads(check_unsealed(path).read_text())
    if report.get("fit_manifest") != binding or report.get("profile") is not True:
        raise ValueError("live qualification used another drawing or acquisition inventory")
    warm = report["warm"]
    busy = warm["warm_gpu_busy_pct"]
    epoch_s = warm["warm_wall_ms_per_step"] * report["plan"]["steps"] / 1000
    limit = V4_FIT_LIMIT_S * 60941 / V4_EPOCH_OWNERS
    if busy is None or busy < V4_MIN_GPU_BUSY_PCT or epoch_s > limit:
        raise RuntimeError(f"fit path has not qualified: {busy}% warm GPU and {epoch_s:.2f}s projected quarter epoch")


def fit(drawings, acquisitions, out, profile_steps, profile):
    from scripts.specworld.prepare_fragment_reader_acquisitions import open_acquisitions
    from scripts.specworld.prepare_fragment_reader_drawings import open_drawings

    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("quarter reader GPU work requires mlq and gpuscope")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        raise FileExistsError(out)
    draws, acqs = open_drawings(drawings), open_acquisitions(acquisitions)
    keys, held, binding = prepare_binding(drawings, acquisitions, out, draws, acqs)
    if profile is not None:
        require_live_profile(profile, binding)
    specs = shapes()
    feed = Feed(draws, acqs, keys, held, specs)
    device = training_device()
    torch.manual_seed(2603)
    model = FragmentReader(reader_config()).to(device).train()
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=torch.tensor(0. if profile_steps else 3e-4, device=device),
                            fused=True, capturable=True, weight_decay=0.)
    ema = EMA(params, decay=.99, fused=True)
    saved = out / "last.pt"
    step, start, best, bad, history = 0, 0, math.inf, 0, []
    if saved.exists():
        state = torch.load(saved, map_location=device, weights_only=True)
        if profile_steps or state["fit_manifest"] != binding:
            raise ValueError("wrong checkpoint for quarter resume")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        ema.load_state_dict(state["ema"])
        step, start, best, bad, history = (state[k] for k in ("step", "epoch", "best", "bad", "history"))

    pool = torch.cuda.graph_pool_handle()
    update, assess, tail = [], [], []
    for s in specs:
        b = StaticBatch(s, device)
        fn = compiled(lambda x, s=s: objective(model, s, x, mining=(None, LIMITS)), variants=2, fullgraph=True)
        update.append(BucketStep(b, fn, opt, torch.empty(4, device=device), clip=1., ema=ema, pool=lambda: pool))
        score = compiled(lambda x, s=s: scores(model, s, x), variants=4, fullgraph=True)
        assess.append(GraphedForward(model, score, b, torch.bfloat16, pool=lambda: pool))
        tail.append(score)

    valid_desc = feed.epoch(0, validate=True)
    workers = max(1, min(4, grant() - 1))
    with ThreadPoolExecutor(workers) as threads, FitThroughput() as throughput, usage.Scope() as scope:
        if bad >= VAL_PATIENCE:
            finish(out, binding, history, verify_update_counts(opt, ema, params, step), scope)
            return
        for epoch in count(start + 1):
            desc = feed.epoch(epoch)
            epoch_steps = len(desc)
            if profile_steps:
                desc = desc[:profile_steps]
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            epoch_start = first_t = time.monotonic()
            begin.record()
            seen, nstep = 0, 0
            warm = []
            for tier, n, bufs in prefetch(feed, desc, threads, workers * 2):
                if nstep == min(20, len(desc) // 2):
                    end.record()
                    end.synchronize()
                    begin = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    begin.record()
                    first_t = time.monotonic()
                    warm_step = nstep
                if len(bufs) > 1:
                    split_update(bufs, update[tier].batch, tail[tier], opt, ema, params)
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
            if profile_steps:
                receipt.write(out / "result.json", {
                    "format": FORMAT, "profile": True, "training_owners": seen, "updates": counts, "epochs": 0,
                    "fit_manifest": binding,
                    "plan": {"steps": epoch_steps, "owners": int((~held).sum())},
                    "warm": timing, "usage": scope.report(),
                })
                return
            if seen != int((~held).sum()):
                raise RuntimeError("incomplete quarter fit epoch")

            with ema.applied(), torch.no_grad():
                acc = torch.zeros((), device=device)
                rr_sum, rr_bags = torch.zeros((), device=device), torch.zeros((), device=device)
                vus = 0
                for tier, n, bufs in prefetch(feed, valid_desc, threads, workers * 2):
                    right = torch.zeros((OWNERS, WIDTH), device=device)
                    for buf in bufs:
                        a, _ = assess[tier](buf)
                        right.add_(a)
                    view = assess[tier].batch.views
                    acc.add_(standalone_loss(right, right, view, False) * n)
                    rr, competitive = reciprocal_ranks(right, view["positive"], view["valid"])
                    rr_sum.add_(rr.sum())
                    rr_bags.add_(competitive.sum())
                    vus += n
                val = acc.item() / vus
                val_mrr = (rr_sum / rr_bags).item()
                if not math.isfinite(val) or vus != int(held.sum()):
                    raise RuntimeError("incomplete or nonfinite validation")
                if val < best:
                    save(out / "selected.pt", {"model": model.state_dict(), "format": FORMAT, "fold": 0,
                                                "epoch": epoch, "fit_manifest": binding})
            bad = bad + 1 if val >= best - VAL_MIN_GAIN else 0
            best = min(best, val)
            report = {"epoch": epoch, "val_loss": val, "val_mrr": val_mrr, "best_val_loss": best, "plateau_checks": bad,
                      "training_owners": seen, "validation_owners": vus, "steps": nstep,
                      "epoch_wall_s": time.monotonic() - epoch_start, "timing": timing}
            history.append(report)
            print(json.dumps(report), flush=True)
            save(saved, {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                         "step": step, "epoch": epoch, "best": best, "bad": bad, "history": history,
                         "fit_manifest": binding})
            if bad >= VAL_PATIENCE:
                finish(out, binding, history, counts, scope)
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drawings", type=Path)
    parser.add_argument("acquisitions", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile-steps", type=int, default=0)
    parser.add_argument("--require-profile", type=Path)
    args = parser.parse_args()
    if args.profile_steps < 0 or bool(args.profile_steps) == (args.require_profile is not None):
        parser.error("specify positive profile steps or an admitted live profile receipt")
    fit(*(check_unsealed(path) for path in (args.drawings, args.acquisitions, args.out)),
        args.profile_steps, args.require_profile)


if __name__ == "__main__":
    main()
