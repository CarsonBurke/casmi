"""Sparse owner-formula energies and stable physical nomination over a streaming catalogue."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from casmi.compile_cache import grant
from casmi.inverse import refit
from scripts.discovery import fit_routes, fit_routes_extend, observed_early, rel_issue_oof
from scripts.discovery import fit_routes_stream as feed
from scripts.discovery import observed_search_crossfit_values as products
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

KEEP = 160
DEPTH = 128
PROFILE_PRODUCTS = "f78996edc8fadbb33fa695cb6f938e6854c3740e5f1905dac35e501d8a4507b8"


@triton.jit
def _combine(
    JOBS,
    ROWS,
    SLOPE,
    FOLD,
    ROOTS,
    LUT,
    OFF,
    PUB,
    NATIVE,
    MARGIN,
    ADJUST,
    SCORE,
    N,
    K: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    i = tl.program_id(0) * 4
    u = tl.load(JOBS + i)
    route = tl.load(JOBS + i + 1)
    start = tl.load(JOBS + i + 2)
    stop = tl.load(JOBS + i + 3)
    owner = tl.load(ROWS + u)
    fold = tl.load(FOLD + owner).to(tl.int32)
    coeff = tl.load(SLOPE + owner).to(tl.float64)
    shift = tl.load(MARGIN + route)
    adjustment = tl.load(ADJUST + route).to(tl.float64)
    pos = start + tl.arange(0, R)
    valid = pos < stop
    lo = tl.load(OFF + pos, valid, 0)
    hi = tl.load(OFF + pos + 1, valid, 0)
    idx = lo[:, None] + tl.arange(0, C)[None, :]
    live = idx < hi[:, None]
    code = tl.load(ROOTS + idx, live, 0).to(tl.int32)
    terms = tl.load(LUT + owner.to(tl.int64) * 16384 + code, live, 0.0)
    graph = tl.sum(terms.to(tl.float64), axis=1).to(tl.float32)
    value = tl.load(NATIVE + u * N + pos, valid, 0.0)
    public = tl.load(PUB + fold * N + pos, valid, 0.0)
    energy = value.to(tl.float64) * coeff + shift
    energy = energy + public.to(tl.float64) + graph.to(tl.float64) + adjustment
    tl.store(SCORE + u * (N + K) + K + pos, energy, valid)


def upload(x):
    return torch.as_tensor(x, device="cuda")


def product_array(tiles, pin, profile):
    n = len(tiles["margin"])
    if not profile:
        require(pin != PROFILE_PRODUCTS, "profile-only calibration")
        return products.load_values(pin, feed.layout.SOURCE, n)
    # Only measured pilot rows were available at the first timing run.
    wave = fit_routes.load(fit_routes_extend.WAVE)
    values = products.load_values(PROFILE_PRODUCTS, wave.sha256, len(wave.routes.owner))
    counts = fit_routes.ROOT / feed.layout.SOURCE / "counts"
    doc = fit_routes.ROOT / feed.layout.SOURCE / "receipt.json"
    import json

    require(
        data.digest(doc) == feed.layout.SOURCE
        and data.digest(counts) == json.loads(doc.read_bytes())["files"]["counts"],
        "changed FIT rows",
    )
    axis = np.r_[0, np.fromfile(counts, "<i4").cumsum()]
    before = axis[wave.rows]
    sizes = axis[wave.rows + 1] - before
    require(axis[-1] == n and np.array_equal(sizes, np.diff(wave.routes.offsets)), "changed profile owner")
    x = np.zeros(n, np.float32)
    x[np.repeat(before - wave.routes.offsets[:-1], sizes) + np.arange(len(values))] = values
    return x


def encode(owners, routing, rows, models):
    physical = rel_issue_oof.spectra(owners)
    table = data.Device(rel_issue_oof.kernel._observations(physical, physical))
    q = torch.empty(
        (len(rows), models[0].log_odds.out_features + models[0].query.out_features), device="cuda"
    )
    for route, model in enumerate(models):
        take = np.flatnonzero(routing[rows] == route)
        for i in range(0, len(take), data.BATCH):
            ix = take[i : i + data.BATCH]
            ids = upload(rows[ix])
            index, weight = table.observations(ids)
            q[upload(ix)] = model.spectrum(index, weight.float(), kernel=rel_issue_oof.kernel.base.KERNEL)[0]
    require(q.isfinite().all().item(), "nonfinite query")
    return q


@dataclass
class Priors:
    lut: torch.Tensor
    slope: torch.Tensor
    fold: torch.Tensor
    margin: torch.Tensor
    adjustment: torch.Tensor


class Prefix:
    def __init__(self, n):
        self.score = torch.full((n, KEEP), -torch.inf, dtype=torch.float64, device="cuda")
        self.address = torch.full((n, KEEP), -1, dtype=torch.int32, device="cuda")
        self.native = torch.zeros((n, KEEP), device="cuda")

    def update(self, frame, owners, e, raw):
        # Earlier blocks have smaller physical ids. Preserving order on ties
        # is therefore equivalent to sorting the full list in physical order.
        e[:, :KEEP] = self.score[owners]
        if len(frame.banned):
            e[:, upload(frame.banned) + KEEP] = -torch.inf
        order = torch.argsort(e, dim=1, descending=True, stable=True)[:, :KEEP].contiguous()
        z = e.gather(1, order)
        new = order >= KEEP
        saved = order.clamp_max(KEEP - 1)
        ids = torch.where(
            new, order.int() - KEEP + frame.block * feed.TILE, self.address[owners].gather(1, saved)
        )
        value = torch.where(
            new, raw.gather(1, (order - KEEP).clamp_min(0)), self.native[owners].gather(1, saved)
        )
        valid = torch.isfinite(z)
        self.score[owners] = z
        self.address[owners] = torch.where(valid, ids, -1)
        self.native[owners] = torch.where(valid, value, 0.0)


def projection(query, models, shifts, packed, split, *, verify=False):
    bits = refit.unpack(packed, shifts).float()
    code = bits.new_empty((len(bits), query.size(1)))
    fixed = bits.size(1)
    F.normalize(bits, dim=1, out=code[:, :fixed])
    native = query.new_empty((len(query), len(code)))
    for pick, model in zip((slice(0, split), slice(split, None)), models, strict=True):
        if len(query[pick]):
            F.normalize(model.structure(bits), dim=1, out=code[:, fixed:])
            torch.mm(query[pick], code.T, out=native[pick])
            if verify:
                require(torch.equal(native[pick], query[pick] @ model.candidate(bits).T), "native mismatch")
    return native


def compare(frame, bias, native, score):
    """Independent float64 NumPy composition over sampled real sparse spans."""
    probe = frame.jobs[np.linspace(0, len(frame.jobs) - 1, min(1024, len(frame.jobs)), dtype=int)]
    u, branch, j, end = probe.T
    ix = (j + end - 1) // 2
    owner = frame.owners[u]
    w = bias.slope[upload(owner)].cpu().numpy()
    fold = bias.fold[upload(owner)].cpu().numpy()
    before = bias.margin[upload(branch)].cpu().numpy()
    adj = bias.adjustment[upload(branch)].cpu().numpy()
    origin = frame.ptr[ix]
    steps = np.arange(192, dtype=np.int32)
    pos = origin[:, None] + steps
    on = pos < frame.ptr[ix + 1, None]
    local = np.where(on, frame.codes[np.where(on, pos, 0)], 0)
    response = bias.lut[upload(owner[:, None]), upload(local.astype(np.int32))].cpu().numpy()
    graph = np.where(on, response, 0).sum(1, dtype=np.float64).astype(np.float32)
    offset = frame.public[fold, ix]
    expected = (
        native[upload(u), upload(ix)].cpu().numpy().astype(np.float64) * w + before + offset + graph + adj
    )
    actual = score[upload(u), upload(ix + KEEP)].cpu().numpy()
    error = float(abs(actual - expected).max())
    require(error <= 3e-6, "sparse graph price mismatch")
    return error


def sweep(models, q, bias, catalogue, indices, tiles, routes, windows, *, verify):
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    winners = Prefix(len(q))
    timings = []
    owner_count = operations = native_rows = budget = 0
    cols = rows = 0
    sample = set(a for a, _ in windows)
    measured = []
    for frame in feed.feed(tiles, catalogue, indices, routes, windows, max(1, min(3, grant() - 1))):
        i = frame.block
        s = frame.split
        u = len(frame.owners)
        n = len(frame.packed)
        validate = verify and i in sample
        clock = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if verify else None
        if verify:
            clock[0].record()
        owners = upload(frame.owners)
        packed = upload(frame.packed)
        chunks = upload(frame.jobs)
        off, codes, public = map(upload, (frame.ptr, frame.codes, frame.public))
        if verify:
            clock[1].record()
        native = projection(q.index_select(0, owners), models, shifts, packed, s, verify=validate)
        if verify:
            clock[2].record()
        score = torch.full((u, n + KEEP), -torch.inf, dtype=torch.float64, device="cuda")
        _combine[(len(chunks),)](
            chunks,
            owners,
            bias.slope,
            bias.fold,
            codes,
            bias.lut,
            off,
            public,
            native,
            bias.margin,
            bias.adjustment,
            score,
            n,
            KEEP,
            feed.CHUNK,
            256,
            num_warps=4,
            enable_fp_fusion=False,
        )
        if verify:
            clock[3].record()
            if validate:
                measured.append(compare(frame, bias, native, score))
        winners.update(frame, owners, score, native)
        if verify:
            clock[4].record()
            if not validate:
                timings.append(clock)
        cols += n
        rows += 1
        native_rows += n * ((s > 0) + (s < u))
        operations += u * n
        owner_count += u
        budget += tiles["counts"][i, 1]
        if not verify and rows % 500 == 0:
            print("tile", rows, cols, int(budget), flush=True)
    torch.cuda.synchronize()
    stats = dict(
        tiles=rows,
        physical=cols,
        native=native_rows,
        rectangle=operations,
        owners=owner_count,
        slots=int(budget),
        checks=measured,
    )
    if verify:
        stat = np.array([[z[j].elapsed_time(z[j + 1]) for j in range(4)] for z in timings])
        stats.update(mean_ms=stat.mean(0).tolist(), p90_ms=np.quantile(stat, 0.9, axis=0).tolist())
    return winners, stats


def now():
    torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def run(structure, teacher, prior, head, products_pin, *, profile):
    torch.set_float32_matmul_precision("highest")
    start = now()
    tiles = feed.layout.load(feed.LAYOUT)
    grid = fit_routes.observed_search.catalogue()
    windows = feed.graph.WINDOWS if profile else ((0, len(tiles["counts"])),)
    if profile:
        ptr = tiles["ptr"]
        rows = np.unique(np.concatenate([tiles["span"][ptr[a] : ptr[b], 0] for a, b in windows]))
    else:
        rows = np.arange(fit_routes.N, dtype=np.int32)
    indices = np.full(fit_routes.N, -1, np.int32)
    indices[rows] = np.arange(len(rows))
    owners, routes, models = structure.load(teacher)
    require(np.array_equal(owners, fit_routes.owners()), "changed OOF roster")
    q = encode(owners, routes, rows, models)
    projected = now()
    print("projected", len(rows), projected - start, flush=True)
    bank = prior.load(head)
    require(
        np.array_equal(bank.owners, owners) and np.array_equal(routes, (bank.folds > 2).astype(np.uint8)),
        "mixed calibration or search exclusion",
    )
    table = prior.scalar_tables(bank, rows, tensor=True)
    coeff = bank.coefficients(rows, "joint")
    terms = np.stack(
        [
            observed_early.public_table(bank.coefficients(np.flatnonzero(bank.folds == k)[:1])[0, -12:])
            for k in range(1, 5)
        ]
    )
    fold = upload(bank.folds[rows] - 1)
    del bank
    bias = Priors(
        table,
        upload(coeff[:, 0]),
        fold,
        upload(tiles["margin"]),
        upload(product_array(tiles, products_pin, profile)),
    )
    catalogue = feed.Catalogue(grid, tiles["off"], terms)
    prices = now()
    print("context", prices - projected, flush=True)
    selected, info = sweep(models, q, bias, catalogue, indices, tiles, routes, windows, verify=profile)
    end = now()
    info.update(
        inputs_s=projected - start,
        prior_s=prices - projected,
        sweep_s=end - prices,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
    )
    print("done", info, flush=True)
    return selected, info
