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
from scripts.discovery import (
    fit_prior,
    fit_routes,
    fit_routes_extend,
    fit_routes_support,
    observed_early,
    rel_issue_oof,
)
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
    TRANSFER,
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
    coeff = tl.load(SLOPE + 2 * owner).to(tl.float64)
    alt_coeff = tl.load(SLOPE + 2 * owner + 1).to(tl.float64)
    shift = tl.load(MARGIN + route)
    adjustment = tl.load(ADJUST + route).to(tl.float64)
    pos = start + tl.arange(0, R)
    valid = pos < stop
    lo = tl.load(OFF + pos, valid, 0)
    hi = tl.load(OFF + pos + 1, valid, 0)
    # The matched arm costs one extra reduction. Both FP32 responses
    # share the same random 64-bit read and owner-specific memory cell.
    graph_sum = tl.full((R,), 0.0, tl.float64)
    alt_sum = tl.full((R,), 0.0, tl.float64)
    for k in range(0, tl.max(hi - lo, 0), C):
        idx = lo[:, None] + k + tl.arange(0, C)[None, :]
        live = idx < hi[:, None]
        code = tl.load(ROOTS + idx, live, 0).to(tl.int32)
        pair = tl.load(LUT + owner.to(tl.int64) * 16384 + code, live, 0)
        terms = pair.to(tl.uint32).to(tl.float32, bitcast=True)
        alternate = (pair >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
        graph_sum += tl.sum(terms.to(tl.float64), axis=1)
        alt_sum += tl.sum(alternate.to(tl.float64), axis=1)
    graph = graph_sum.to(tl.float32)
    alt_graph = alt_sum.to(tl.float32)
    value = tl.load(NATIVE + u * N + pos, valid, 0.0)
    public = tl.load(PUB + fold * N + pos, valid, 0.0)
    energy = value.to(tl.float64) * coeff + shift
    energy = energy + public.to(tl.float64) + graph.to(tl.float64) + adjustment
    tl.store(SCORE + u * (N + K) + K + pos, energy, valid)
    control = value.to(tl.float64) * alt_coeff + shift + alt_graph.to(tl.float64) + adjustment
    tl.store(TRANSFER + u * N + pos, control, valid)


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


def dual(bank, rows, *, verify):
    """One ion-memory projection, two donor-only linear forms on exactly the same codes."""
    out = torch.empty((len(rows), observed_early.VOCAB, 2), dtype=torch.float32, device="cuda")
    arms = ("joint", "transfer")
    for k in range(1, 5):
        selected = np.flatnonzero(bank.folds[rows] == k)
        memory, active, params = bank.models[k]
        slopes = [fit_prior._slopes(params[arm]["coeff"]) for arm in arms]
        destination = upload(selected)
        for start in range(0, len(selected), 1024):
            take = selected[start : start + 1024]
            chunk = upload(bank.ions[rows[take]])
            cells = fit_prior.model.ion_cells(chunk, chunk[..., 0] > 0).index_select(1, active)
            for j in range(0, len(cells), 256):
                context = observed_early.core._table(memory, cells[j : j + 256])
                ids = destination[start + j : start + j + len(context)]
                out[ids] = torch.stack([(context * w).sum(-1) for w in slopes], -1)
    if verify:
        # Compare identical GEMM extents. A truncated last block can change
        # cuBLAS's BF16 reduction even when the adjacent owners are disjoint.
        sample = np.concatenate([np.flatnonzero(bank.folds[rows] == k)[:256] for k in range(1, 5)])
        for i, arm in enumerate(arms):
            ref = fit_prior.scalar_tables(bank, rows[sample], arm=arm, tensor=True)
            require(torch.equal(ref, out[upload(sample), :, i]), "fused memory basis mismatch")
            tail = fit_prior.scalar_tables(bank, rows[:1024], arm=arm, tensor=True)
            discrepancy = (tail - out[:1024, :, i]).abs()
            print("partial cuBLAS", arm, discrepancy.max().item(), int((discrepancy > 0).sum()), flush=True)
    return out


class Prefix:
    def __init__(self, n):
        self.score = torch.full((n, KEEP), -torch.inf, dtype=torch.float64, device="cuda")
        self.address = torch.full((n, KEEP), -1, dtype=torch.int32, device="cuda")
        self.native = torch.zeros((n, KEEP), device="cuda")
        self.transfer = torch.full((n, KEEP), -torch.inf, device="cuda")
        self.flags = torch.zeros((n, KEEP), dtype=torch.uint8, device="cuda")

    def update(self, frame, owners, e, raw, control, flags, *, diagnostic=None, verify=False):
        # Earlier blocks have smaller physical ids. Preserving order on ties
        # is therefore equivalent to sorting the full list in physical order.
        e[:, :KEEP] = self.score[owners]
        if len(frame.banned):
            e[:, upload(frame.banned) + KEEP] = -torch.inf
        if diagnostic is not None:
            fit_routes_support.observe(diagnostic, owners, flags, e[:, KEEP:], verify=verify)
        order = torch.argsort(e, dim=1, descending=True, stable=True)[:, :KEEP].contiguous()
        z = e.gather(1, order)
        new = order >= KEEP
        saved = order.clamp_max(KEEP - 1)
        ids = torch.where(
            new, order.int() - KEEP + frame.block * feed.TILE, self.address[owners].gather(1, saved)
        )
        loc = (order - KEEP).clamp_min(0)
        value = torch.where(new, raw.gather(1, loc), self.native[owners].gather(1, saved))
        transfer = torch.where(new, control.gather(1, loc), self.transfer[owners].gather(1, saved))
        members = torch.where(new, flags.byte()[loc], self.flags[owners].gather(1, saved))
        valid = torch.isfinite(z)
        self.score[owners] = z
        self.address[owners] = torch.where(valid, ids, -1)
        self.native[owners] = torch.where(valid, value, 0.0)
        self.transfer[owners] = torch.where(valid, transfer, -torch.inf)
        self.flags[owners] = torch.where(valid, members, 0)

    def outside(self, rows, ions, coeff):
        """Only complete retained supports may enter the transported miss model."""
        joint = self.score[:, :DEPTH].float()
        alt = self.transfer[:, :DEPTH]
        live = self.address[:, :DEPTH] >= 0
        require(
            live.any(1).all().item()
            and torch.equal(live, torch.isfinite(joint))
            and torch.equal(live, torch.isfinite(alt)),
            "invalid conditional support",
        )
        result = joint.new_empty((len(rows), 2))
        for start in range(0, len(rows), 2048):
            s = slice(start, start + 2048)
            observed = upload(ions[rows[s]])
            for i, z in enumerate((joint[s], alt[s])):
                x = fit_prior.model.null_features(z, live[s], self.native[s, :DEPTH], observed)
                result[s, i] = z.logsumexp(1) + (x * upload(coeff[i][s])).sum(1)
        require(result.isfinite().all().item(), "invalid outside energy")
        return result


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


def compare(frame, bias, native, score, transfer):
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
    graph = np.where(on[..., None], response, 0).sum(1, dtype=np.float64).astype(np.float32)
    offset = frame.public[fold, ix]
    value = native[upload(u), upload(ix)].cpu().numpy().astype(np.float64)
    expected = value * w[:, 0] + before + offset + graph[:, 0] + adj
    actual = score[upload(u), upload(ix + KEEP)].cpu().numpy()
    control = (value * w[:, 1] + before + graph[:, 1] + adj).astype(np.float32)
    require(np.array_equal(transfer[upload(u), upload(ix)].cpu().numpy(), control), "control mismatch")
    error = float(abs(actual - expected).max())
    require(error <= 3e-6, "sparse graph price mismatch")
    return error


def sweep(models, q, bias, catalogue, indices, tiles, routes, windows, *, verify):
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    winners = Prefix(len(q))
    diagnostic = fit_routes_support.initial(len(q))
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
        control = torch.empty_like(native)
        _combine[(len(chunks),)](
            chunks,
            owners,
            bias.slope,
            bias.fold,
            codes,
            bias.lut.view(torch.int64),
            off,
            public,
            native,
            bias.margin,
            bias.adjustment,
            score,
            control,
            n,
            KEEP,
            feed.CHUNK,
            64,
            num_warps=4,
            enable_fp_fusion=False,
        )
        if verify:
            clock[3].record()
            if validate:
                measured.append(compare(frame, bias, native, score, control))
        winners.update(
            frame, owners, score, native, control, public[4], diagnostic=diagnostic, verify=validate
        )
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
    winners.mass = fit_routes_support.finish(diagnostic)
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
    if not profile:
        from scripts.discovery import fit_prior_honest, fit_structure

        require(structure is fit_structure and prior is fit_prior_honest, "profile-only calibration")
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
    if not profile:
        require(bank.oof == teacher, "different donor fits")
    table = dual(bank, rows, verify=profile)
    arms = ("joint", "transfer")
    coeff = np.stack([bank.coefficients(rows, a)[:, 0] for a in arms], axis=1)
    null = [bank.outside(rows, a) for a in arms]
    ions = bank.ions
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
        upload(coeff),
        fold,
        upload(tiles["margin"]),
        upload(product_array(tiles, products_pin, profile)),
    )
    catalogue = feed.Catalogue(grid, tiles["off"], terms)
    prices = now()
    print("context", prices - projected, flush=True)
    selected, info = sweep(models, q, bias, catalogue, indices, tiles, routes, windows, verify=profile)
    del q, models, bias, table
    if not profile:
        selected.miss = selected.outside(rows, ions, null)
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
