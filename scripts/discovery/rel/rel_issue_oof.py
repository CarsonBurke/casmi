"""Single-pass, family-routed FIT catalogue scoring without opening target columns."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import fit_projection, refit_spectra, rel_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require

ROOT = rel_issue.ROOT / "oof"


def spectra(owners):
    """Inspect the projection manifest and spectra only. Do not open groups or positive bits."""
    root = fit_projection.ROOT
    read = fit_projection._read
    doc = json.loads(read(root / "receipt.json", fit_projection.RECEIPT_SHA))
    files = doc.pop("files")
    require(doc == fit_projection._header(), "foreign FIT projection")
    counts = doc["binding"]
    sizes = fit_projection._sizes(counts)
    projected = (read(root / k, files[k], sizes[k]) for k in refit_spectra.TYPES)
    x = refit_spectra.Spectra(*projected, refit_spectra.RECEIPT_SHA)
    require(
        np.array_equal(x.owners, owners)
        and data.sha(owners) == counts["owners"]
        and len(x.row_ids(fit_projection.fit_rows())) == len(owners)
        and len(x.scan) == counts["scans"] == 424020,
        "changed FIT observations",
    )
    refit_spectra._validate_csr(x.indptr, x.indices, x.values, len(x))
    return x


@dataclass(frozen=True, slots=True)
class Projection:
    model: torch.nn.Module
    query: torch.Tensor
    owner: np.ndarray
    prefix: np.ndarray


def encode(models, physical, routes, order, *, device="cuda"):
    """Each owner traverses exactly one encoder. Prefix sums index its routed query block."""
    require(
        len(models) == 2
        and routes.shape == order.shape == physical.owners.shape
        and routes.dtype == np.uint8
        and np.array_equal(np.unique(routes), np.arange(2))
        and np.array_equal(np.sort(order), np.arange(len(order))),
        "bad route assignment",
    )
    table = data.Device(kernel._observations(physical, physical), device=device)
    projections = []
    for route, model in enumerate(models):
        active = routes[order] == route
        owner = order[active]
        prefix = np.r_[0, active.cumsum()]
        rows = torch.as_tensor(owner, device=device)
        width = model.log_odds.out_features + model.query.out_features
        query = torch.empty((len(rows), width), device=device, dtype=torch.float32)
        for lo in range(0, len(rows), data.BATCH):
            sl = slice(lo, lo + data.BATCH)
            index, weight = table.observations(rows[sl])
            q, _ = model.spectrum(index, weight.float(), kernel=kernel.base.KERNEL)
            require(q.shape == query[sl].shape and q.dtype == query.dtype, "wrong query shape")
            query[sl] = q
        projections.append(Projection(model, query, owner, prefix))
    require(torch.stack([p.query.isfinite().all() for p in projections]).all().item(), "incomplete queries")
    return projections


def _ranges(projections, layout, tile, packed):
    """Arrange packed rows into route-0-only, shared and route-1-only spans.

    Group membership is constant for a physical formula. Sorting a few formula
    ranges before unpacking avoids a second read or a route-specific dense copy.
    """
    lo, hi, span = tile
    first, last = np.searchsorted(layout.query_off, [span.start, span.stop])
    edges = layout.query_off[first : last + 1]
    left, right = (np.diff(p.prefix[edges]) > 0 for p in projections)
    begin = np.maximum(lo, layout.off[first:last])
    end = np.minimum(hi, layout.off[first + 1 : last + 1])
    size = end - begin
    role = 1 + right.astype(np.int8) - left.astype(np.int8)
    order = np.argsort(role, kind="stable")
    offsets = np.empty_like(size)
    offsets[order] = size[order].cumsum() - size[order]
    if not np.array_equal(offsets, begin - lo):
        packed = torch.cat([packed[begin[g] - lo : end[g] - lo] for g in order])
    ranges = (slice(0, int(size[left].sum())), slice(int(size[~right].sum()), hi - lo))
    return packed, layout.off[first:last], offsets, ranges


def _store(prices, scores, layout, rows, tile, physical, offsets, shift):
    lo, hi, _ = tile
    base = layout.starts[rows]
    left = np.maximum(lo, base)
    lengths = np.minimum(hi, layout.ends[rows]) - left
    read = offsets[np.searchsorted(physical, base)] - shift
    write = layout.scores[rows] + left - base
    for j, (src, dst, count) in enumerate(zip(read, write, lengths, strict=True)):
        prices[dst : dst + count].copy_(scores[j, src : src + count])


def _price(projections, layout, prices, tile, packed, shifts, verify):
    """The two models share normalized fixed bits, never a learned projection or query."""
    lo, hi, span = tile
    packed, physical, offsets, ranges = _ranges(projections, layout, tile, packed)
    bits = refit.unpack(packed, shifts).float()
    fixed = bits.shape[1]
    code = bits.new_empty((hi - lo, projections[0].query.shape[1]))
    F.normalize(bits, dim=1, out=code[:, :fixed])
    inputs = comparisons = 0
    for i, p in enumerate(projections):
        a = p.prefix[span.start]
        b = p.prefix[span.stop]
        if a == b:
            continue
        query = p.query[a:b]
        select = ranges[i]
        active = bits[select]
        candidate = code[select]
        F.normalize(p.model.structure(active).float(), dim=1, out=candidate[:, fixed:])
        scores = query @ candidate.T
        if not verify[i]:
            require(torch.equal(scores, query @ p.model.candidate(active).T), "native price mismatch")
            verify[i] = True
        _store(prices, scores, layout, p.owner[a:b], tile, physical, offsets, select.start)
        inputs += len(active)
        comparisons += scores.numel()
    return inputs, comparisons


def sweep(projections, reader, layout, windows):
    device = projections[0].query.device
    prices = torch.full((int(layout.scores[-1]),), torch.nan, device=device)
    shifts = torch.arange(7, -1, -1, device=device).byte()
    expected = previous = 0
    stats = []
    for start, stop in windows:
        require(previous <= start < stop <= layout.off[-1], "overlapping or invalid profile windows")
        if device.type == "cuda":
            torch.cuda.synchronize()
        before = perf_counter()
        count = rows = rectangles = 0
        reads = reader.read_seconds
        cursor = start
        verify = [False] * len(projections)
        for a, b, span, packed in reader.read(start, stop):
            require(a == cursor and len(packed) == b - a, "stream skipped or repeated representatives")
            cursor = b
            projected, pairs = _price(projections, layout, prices, (a, b, span), packed, shifts, verify)
            count += 1
            rows += projected
            rectangles += pairs
        if device.type == "cuda":
            torch.cuda.synchronize()
        require(cursor == stop, "truncated stream")
        stats.append(
            dict(
                rows=stop - start,
                projections=int(rows),
                rectangle=rectangles,
                tiles=count,
                parity=verify,
                seconds=perf_counter() - before,
                reads=reader.read_seconds - reads,
            )
        )
        expected += np.maximum(0, np.minimum(layout.ends, stop) - np.maximum(layout.starts, start)).sum()
        previous = stop
    require(prices.isfinite().sum(dtype=torch.int32).item() == expected, "incomplete or extra prices")
    return prices, stats


def binding(fit, bank, layout):
    """Rebuild the OOF plan without opening any witness or score file."""
    from scripts.discovery import rel_bank, rel_bank_io, rel_oof

    contract = rel_oof._contract(rel_oof._plan())
    doc = rel_oof.read_receipt(rel_oof.ROOT / "fit.json", fit)
    n, total, _ = rel_issue.POPULATION["fit"]
    require(
        doc["contract"] == contract
        and doc["profile"] is False
        and bank.sha256 == rel_bank.RECEIPT_SHA
        and len(bank.owners) == n
        and int(layout.scores[-1]) == total
        and data.sha(bank.owners) == contract["owners"]
        and kernel.base.KERNEL == "dense",
        "wrong OOF scoring role",
    )
    return dict(
        schema="casmi.discovery.rel-oof-scores.v1",
        catalogue=bank.sha256,
        fit=fit,
        projection=fit_projection.RECEIPT_SHA,
        routes=contract["routes"],
        owners=contract["owners"],
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                rel_oof,
                rel_bank,
                rel_bank_io,
                rel_issue,
                kernel,
                kernel.stream,
                kernel.base,
                data,
                refit,
                fit_projection,
                refit_spectra,
            )
        },
        issuer=data.digest(__file__),
        offsets=data.sha(layout.scores),
        representative=data.sha(bank.rep_start),
        group=data.sha(bank.group),
        shape=[1, total],
        allow_promotion=False,
    )


@torch.inference_mode()
def score(fit, bank, layout, proof, profile):
    from scripts.discovery import rel_bank_io, rel_oof

    owners, routes, models = rel_oof.load(fit)
    require(
        np.array_equal(owners, bank.owners)
        and data.sha(routes) == proof["routes"]
        and all(kernel.can_share(model) and model.query.out_features == 1024 for model in models),
        "incompatible route or projection",
    )
    q = encode(models, spectra(owners), routes, layout.order)
    stream = kernel.stream
    end = int(bank.off[-1])
    windows = (
        [(i, i + 32 * stream.TILE) for i in (end // 16, end // 2, 7 * end // 8)] if profile else [(0, end)]
    )
    prices, timings = sweep(q, rel_bank_io.Stream(bank, layout), layout, windows)
    require(all(all(t["parity"]) for t in timings), "missing route parity")
    groups = np.bincount(bank.group[routes == 0], minlength=len(bank.off) - 1)
    joint = (groups > 0) & (groups < np.bincount(bank.group))
    lower = end + int(np.diff(bank.off)[joint].sum())
    if not profile:
        require(timings[0]["projections"] == lower, "repeated or missing routed structure")
    return prices, dict(timings=timings, minimum_projected=lower, route_queries=np.bincount(routes).tolist())


def publish(prices, report, scope):
    require(
        prices.dtype == torch.float32 and [1, prices.numel()] == report["binding"]["shape"],
        "wrong price format",
    )
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        h = hashlib.sha256()
        with (stage / "scores.f32").open("xb") as out:
            for part in prices.split(2**24):
                host = part.cpu().numpy()
                require(out.write(host) == host.nbytes, "short write")
                h.update(host)
        report.update(sha256=h.hexdigest(), usage=usage.process(), scope=scope.report())
        (stage / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(ROOT)
    return data.digest(ROOT / "scores.json")


def main():
    from scripts.discovery import rel_bank

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue", "select"))
    parser.add_argument("--fit", required=True)
    parser.add_argument("--tape")
    args = parser.parse_args()
    with usage.Scope() as scope:
        bank, layout = rel_bank.open_bank()
        proof = binding(args.fit, bank, layout)
        if args.command == "select":
            require(args.tape is not None, "missing score receipt")
            z = kernel.open_prices(ROOT, args.tape, proof)[0]
            menu = rel_issue.binding("fit", bank, layout, args.fit, args.tape)
            print("FIT", rel_issue.publish(menu, bank, *rel_issue.select(z, bank, layout), scope), flush=True)
        else:
            require(not ROOT.exists() and not ROOT.is_symlink(), "existing OOF release")
            kernel.base.configure()
            z, report = score(args.fit, bank, layout, proof, args.command == "profile")
            require(proof == binding(args.fit, *rel_bank.open_bank()), "inputs changed while scoring")
            report.update(
                binding=proof,
                allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
            if args.command == "issue":
                print("Tape", publish(z, report, scope), flush=True)
            print(
                "Timings",
                report["timings"],
                report["minimum_projected"],
                report["allocated_gib"],
                report["reserved_gib"],
            )
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
