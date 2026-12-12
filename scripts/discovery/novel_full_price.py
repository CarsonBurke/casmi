"""Structure nominations for measured source compositions, with per-role exclusions."""

import argparse
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import refit
from scripts.discovery import (
    fit_routes_stream,
    fit_routes_sweep,
    fit_structure,
    observed_bank,
    observed_issue,
    refit_model,
)
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_full_context as context
from scripts.discovery import novel_full_spans as grid
from scripts.discovery import rel_completion_raw_caps as caps
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = grid.ROOT
CONTEXT = "0de3fcc696cd2d0e043d56eae612eecfdee93d501826d4f0ca68ffe88af48dec"
FIT = "663d21efae0d06751a1f62ccc42fa5ad76a365e9cb4dd5277105d10b4039e4f6"
DEV = grid.origin.prior.binding()["model_query"]
KEEP = 2048
TILE = grid.TILE
ARMS = ("measured", "calibrated")
upload = fit_routes_sweep.upload


def binding():
    return dict(
        plan=context.LAYOUT,
        contexts=CONTEXT,
        precursor=context.binding(),
        fit_structure=FIT,
        development=DEV,
        depth=KEEP,
        arms=list(ARMS),
        operators={
            m.__name__: io.digest(m.__file__)
            for m in (caps, observed_issue, fit_structure, fit_routes_sweep, fit_routes_stream, refit)
        },
        price=io.digest(__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def queries(doc, table):
    owner, routing, models = fit_structure.load(FIT)
    rows = table["source"][table["role"] == 1]
    require(
        len(np.unique(rows)) == len(rows) and np.array_equal(np.sort(rows), grid.origin.sample()),
        "changed case-control ordinals",
    )
    for name in ("profile", "fit"):
        part = doc["reports"][name]
        ids = rows[part["start"] : part["start"] + part["n"]]
        require(part["owners"] == io.sha(owner[ids]), "wrong family assignment")
    q = fit_routes_sweep.encode(owner, routing, rows, models)
    stems = [m.structure for m in models]
    require(all(m.policy == "catalogue" and not m.training for m in models), "wrong OOF tower")
    del models
    known, receipt = caps.data(DEV)
    base = len(rows)
    for name in grid.ROLES[1:]:
        meta = receipt["roles"][name]
        part = doc["reports"][name]
        ix = slice(base, base + part["n"])
        require(
            part["start"] == base
            and part["n"] == meta["n"]
            and part["owners"] == meta["owners"]
            and meta["raw"] == grid.origin.binding(name)["source"]
            and np.array_equal(table["source"][ix], np.arange(part["n"]))
            and np.all(table["role"][ix] == 1 << grid.ROLES.index(name)),
            "wrong exposed inputs",
        )
        base += part["n"]
    model = observed_issue.restore()
    require(model.policy == "catalogue" and not model.training, "wrong exposed tower")
    stems.append(model.structure)
    query = torch.cat((q, upload(known)))
    require(
        len(query) == len(table["source"]) == base and query.shape[1] == refit.BITS + 1024,
        "misaligned observations",
    )
    return query, np.r_[routing[rows], np.full(len(known), 2, np.int32)].astype(np.int32), stems


def stream(table, routes, windows):
    bank = observed_bank.index(observed_bank.ROOT, grid.resource.SHA)
    pending = deque()
    source = np.arange(len(routes), dtype=np.int32)
    workers = max(1, grant() - 1)

    def decode(fd, i):
        lo, hi = map(int, bank.off[i : i + 2])
        result = bank.unpack(i, os.pread(fd, hi - lo, lo))
        os.posix_fadvise(fd, lo, hi - lo, os.POSIX_FADV_DONTNEED)
        return result

    def finish(task):
        block, future = task
        ids, _, jobs = fit_routes_stream.plan(table, block, source, routes)
        return block, ids, jobs, np.bincount(routes[ids], minlength=3), future.result()

    with bank.file.open("rb") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        for block in windows:
            pending.append((int(block), pool.submit(decode, f.fileno(), int(block))))
            if len(pending) >= 2 * workers + 1:
                yield finish(pending.popleft())
        while pending:
            yield finish(pending.popleft())


@triton.jit
def _mix(
    JOBS, OWNER, ROLE, ALLOW, SCORE, ADJUSTED, NATIVE, OUTPUT, N, STRIDE, K: tl.constexpr, R: tl.constexpr
):
    base = tl.program_id(0) * 4
    u = tl.load(JOBS + base)
    branch = tl.load(JOBS + base + 1)
    ix = tl.load(JOBS + base + 2) + tl.arange(0, R)
    stop = tl.load(JOBS + base + 3)
    role = tl.load(ROLE + tl.load(OWNER + u))
    active = ix < stop
    enabled = (role & tl.load(ALLOW + ix, active, 0)) != 0
    native = tl.load(NATIVE + u * N + ix, active, 0.0)
    measured = native + tl.load(SCORE + branch)
    calibrated = native + tl.load(ADJUSTED + branch)
    addr = u * (N + K) + ix + K
    tl.store(OUTPUT + addr, measured, active & enabled)
    tl.store(OUTPUT + addr + STRIDE, calibrated, active & enabled)


def project(query, stems, counts, shifts, packed, verify):
    bits = refit.unpack(packed, shifts).float()
    code = bits.new_empty((len(bits), query.shape[1]))
    fixed = bits.shape[1]
    F.normalize(bits, dim=1, out=code[:, :fixed])
    scores = query.new_empty((len(query), len(bits)))
    lo = 0
    for n, stem in zip(counts, stems, strict=True):
        if not n:
            continue
        sl = slice(lo, lo + n)
        F.normalize(stem(bits), dim=1, out=code[:, fixed:])
        torch.mm(query[sl], code.T, out=scores[sl])
        if verify:
            reference = torch.cat((F.normalize(bits), F.normalize(stem(bits))), 1)
            require(torch.equal(scores[sl], query[sl] @ reference.T), "changed native score")
            del reference
        lo += n
    require(lo == len(query), "missing model route")
    return scores


class Prefix:
    """Stable tie resolution by compact representative position for all roles."""

    def __init__(self, n):
        self.score = torch.full((2, n, KEEP), -torch.inf, device="cuda")
        self.address = torch.full_like(self.score, -1, dtype=torch.int32)
        self.native = torch.zeros_like(self.score)

    def push(self, start, owners, raw, scores):
        scores[:, :, :KEEP] = self.score[:, owners]
        order = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :, :KEEP].contiguous()
        best = scores.gather(2, order)
        old = order.clamp_max(KEEP - 1)
        fresh = order >= KEEP
        ids = torch.where(fresh, order.int() + (start - KEEP), self.address[:, owners].gather(2, old))
        new = raw[None].expand(2, -1, -1).gather(2, (order - KEEP).clamp_min(0))
        vals = torch.where(fresh, new, self.native[:, owners].gather(2, old))
        live = torch.isfinite(best)
        self.score[:, owners] = best
        self.address[:, owners] = torch.where(live, ids, -1)
        self.native[:, owners] = torch.where(live, vals, 0.0)

    def values(self):
        require(
            torch.isfinite(self.native).all().item()
            and torch.equal(torch.isfinite(self.score), self.address >= 0),
            "invalid prices",
        )
        return {k: v.cpu().numpy() for k, v in vars(self).items()}


def compare(table, prior, block, active, jobs, raw, scores):
    u, branch, left, right = jobs[np.linspace(0, len(jobs) - 1, min(len(jobs), 2048), dtype=int)].T
    pos = (left + right - 1) // 2
    veto = table["veto"]
    address = block * TILE + pos
    at = np.minimum(np.searchsorted(veto, address), len(veto) - 1)
    legal = (veto[at] != address) | ((table["role"][active[u]] & table["exception"][at]) != 0)
    native = raw[upload(u), upload(pos)].cpu().numpy()
    expected = np.stack([native + v[branch] for v in (table["margin"], prior)])
    expected[:, ~legal] = -np.inf
    actual = scores[:, upload(u), upload(pos + KEEP)].cpu().numpy()
    require(np.array_equal(expected, actual), "wrong projected margin")
    return len(u)


def loop(table, prior, q, routes, models, windows, profile):
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    allow = torch.full((observed_bank.ROWS,), 7, device="cuda", dtype=torch.uint8)
    allow[upload(table["veto"])] = upload(table["exception"])
    role = upload(table["role"])
    measured = upload(table["margin"])
    adjusted = upload(prior)
    prefix = Prefix(len(q))
    checks = rows = prices = 0
    timing = []
    t = perf_counter()
    for idx, (block, ids, jobs, counts, packed) in enumerate(stream(table, routes, windows)):
        verify = profile and idx in (0, len(windows) // 2, len(windows) - 1)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if profile else ()
        if profile:
            events[0].record()
        owner = upload(ids)
        bits = upload(packed)
        pieces = upload(jobs)
        if profile:
            events[1].record()
        raw = project(q[owner], models, counts, shifts, bits, verify)
        if profile:
            events[2].record()
        n = len(packed)
        start = block * TILE
        scores = raw.new_full((2, len(ids), n + KEEP), -torch.inf)
        _mix[(len(jobs),)](
            pieces,
            owner,
            role,
            allow[start:],
            measured,
            adjusted,
            raw,
            scores,
            n,
            scores.stride(0),
            KEEP,
            fit_routes_stream.CHUNK,
            num_warps=1,
        )
        if verify:
            checks += compare(table, prior, block, ids, jobs, raw, scores)
        if profile:
            events[3].record()
        prefix.push(start, owner, raw, scores)
        rows += n * int(np.count_nonzero(counts))
        prices += raw.numel()
        if profile:
            events[4].record()
            if not verify:
                timing.append(events)
        del scores, raw, pieces, bits
        if not profile and (idx + 1) % 1024 == 0:
            print("blocks", idx + 1, "seconds", perf_counter() - t, flush=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - t
    clocks = []
    if profile:
        costs = np.array([[a.elapsed_time(b) for a, b in zip(e[:-1], e[1:], strict=True)] for e in timing])
        clocks = costs.mean(0).tolist()
    return prefix.values(), dict(
        tiles=len(windows), native_rows=rows, padded=prices, checks=checks, loop_s=elapsed, ms=clocks
    )


@torch.inference_mode()
def run(profile):
    start = perf_counter()
    doc, h = grid.load(context.LAYOUT)
    _, a = context.load(CONTEXT)
    q, routes, models = queries(doc, h)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    ready = perf_counter()
    windows = (
        h["profile"]
        if profile
        else np.setdiff1d(np.flatnonzero(h["counts"][:, 0]), h["profile"], assume_unique=True)
    )
    print("prepared", np.bincount(routes), len(windows), ready - start, flush=True)
    out, stats = loop(h, a["adjusted"], q, routes, models, windows, profile)
    require(
        stats["padded"]
        == (
            doc["estimates"]["profile"]
            if profile
            else doc["estimates"]["padded"] - doc["estimates"]["profile"]
        ),
        "missing exposures",
    )
    path = ROOT / ("profile.npz" if profile else "remaining.npz")
    with TemporaryDirectory(dir=ROOT) as scratch:
        tmp = Path(scratch) / path.name
        np.savez(tmp, **out, tiles=windows)
        require(not path.exists(), "already priced")
        tmp.rename(path)
    return dict(
        binding=binding(),
        profile=profile,
        routing=io.sha(routes),
        timing=stats,
        sha=io.digest(path),
        setup_s=ready - start,
        total_s=perf_counter() - start,
    )


def load(pin, profile):
    stem = "profile" if profile else "remaining"
    doc = read_receipt(ROOT / f"{stem}.json", pin)
    require(doc["binding"] == binding() and doc["profile"] is profile, "wrong nomination recipe")
    with np.load(checked(ROOT / f"{stem}.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "remaining"))
    args = parser.parse_args()
    refit_model.configure()
    with usage.Scope() as scope:
        result = run(args.mode == "profile")
    result.update(
        scope=scope.report(),
        process=usage.process(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        gpu=torch.cuda.max_memory_allocated() / 2**30,
    )
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / f"{args.mode}.json", result)
