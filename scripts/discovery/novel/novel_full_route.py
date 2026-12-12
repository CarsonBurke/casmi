"""Projected measured parent windows in the complete permitted structure inventory."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import novel_routes as kernel
from scripts.discovery import fit_routes_issue as fit
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_issue as prior
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_full_route_20261212")
SAMPLE = Path("data/tmp/discovery_novel_fit_unlisted_20261212")
PIN = "93f7c1017337b1059ac4f6f61b3e31566dfb772af23acfac4e762ef156a3dd0f"
DEPTH = 128
ARCHIVE = np.dtype([("code", "<i4"), ("score", "<f4"), ("width", "<i4"), ("masks", "<u8", (2,))])
ROLES = ("fit", *prior.supply.ROLES)
D = len(kernel.DELTA)


def binding(role):
    require(role in ROLES, "unauthorized input role")
    return dict(
        role=role,
        sample=PIN if role == "fit" else None,
        source=fit.routes.binding() if role == "fit" else prior.supply.observed_issue_release.PINS[role][0],
        flags=prior.prior.provenance(False)["flags"],
        inputs=prior.observed_search.PINS,
        depth=DEPTH,
        operators={m.__name__: io.digest(m.__file__) for m in (kernel, kernel.law, kernel.search)},
        code=io.digest(__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


def sample():
    doc = read_receipt(SAMPLE / "receipt.json", PIN)
    require(doc["binding"]["role"] == "fit", "foreign cohort")
    # Only expose the fixed case-control ordinals. No condition or label columns enter.
    with np.load(checked(SAMPLE / "labels.npz", doc["sha"]), allow_pickle=False) as f:
        ix = f["source"]
    require(len(ix) == 3329 and (np.diff(ix) > 0).all(), "wrong FIT ordinals")
    return ix.astype(np.int32)


def inputs(role, stage):
    if role == "fit":
        rows = sample()
        ix = np.arange(len(rows)) % 32 == 0
        rows = rows[ix if stage == "profile" else ~ix]
        x = fit.profile(rows)
        owners = fit.routes.owners()[rows]
        live = np.arange(len(rows))
        banned = kernel.search.exclusions([])
    else:
        raw = prior.supply.raw(role)
        rows = np.arange(len(raw), dtype=np.int32)
        x = raw.batch
        owners = raw.ids
        live = np.flatnonzero(raw.observed)
        banned = raw.banned
        require(
            np.array_equal(raw.observed[live], np.diff(x.owner_offsets))
            and np.array_equal(banned, prior.observed_search.exclusions(role)),
            "changed measurement masks",
        )
    q, a, p = kernel.search.measurements(x)
    ptr = np.r_[0, np.bincount(live[q], minlength=len(rows)).cumsum()]
    return rows, owners, ptr, a, p, x._vocab, banned


def verify(grid, visible, ad, pmz, vocab, result):
    rows, sel, first, score, volume, masks = result
    t = perf_counter()
    full = kernel.law._score(grid, visible, np.zeros(len(ad), int), ad, pmz, vocab, 0)
    old_s = perf_counter() - t
    mapped = visible.groups[full.parent]
    expected = np.zeros_like(masks)
    np.bitwise_or.at(
        expected, (full.branch, full.shift // 64), np.uint64(1) << (full.shift.astype(np.uint64) % 64)
    )
    addresses = np.argsort(first)
    code = first[addresses]
    errors = np.abs(score[addresses] - full.evidence)
    require(
        np.array_equal(masks[addresses], expected)
        and np.array_equal(volume[addresses], np.bincount(full.branch, weights=full.costs))
        and np.array_equal(grid.formula[code // D] + kernel.DELTA[code % D], full.formula)
        and np.array_equal(score[addresses], full.evidence.astype(np.float32)),
        "incomplete raw physical projection",
    )
    top = np.sort(np.argsort(-full.evidence, kind="stable")[:DEPTH])
    mask = np.isin(full.branch, top)
    require(
        np.array_equal(rows.formula, full.formula[top])
        and np.array_equal(rows.parent, mapped[mask])
        and np.array_equal(rows.shift, full.shift[mask])
        and np.array_equal(rows.branch, np.searchsorted(top, full.branch[mask]))
        and np.array_equal(sel, addresses[top])
        and np.allclose(rows.evidence, full.evidence[top], atol=1e-7, rtol=0),
        "rank or eligibility drift",
    )
    return old_s, float(errors.max(initial=0)), len(score)


def compute(grid, hashed, width, ad, pmz, vocab):
    if len(ad):
        return kernel.route(grid, hashed, width, ad, pmz, vocab, DEPTH, archive=True)
    v = np.empty(0, np.int32)
    f = np.empty(0, np.float64)
    r = kernel.law.Routes(v, np.empty((0, 16), np.int16), f, v, v, v, v)
    return r, v, v, f.astype(np.float32), v, np.empty((0, 2), np.uint64)


def process(root, rows, grid, width, ptr, ad, pmz, vocab, profile):
    hashed = kernel.signature(grid.formula)

    def run(i):
        s = slice(*ptr[i : i + 2])
        return compute(grid, hashed, width, ad[s], pmz[s], vocab)

    start = perf_counter()
    initial = run(0)
    warm = perf_counter()
    amount = 16 if profile else 0
    controls = []
    if amount:
        g = np.flatnonzero(width)
        visible = kernel.law.Parents(np.empty(0), np.r_[0, width[g].cumsum()], g, grid.mass[g])
        for i in range(amount):
            s = slice(*ptr[i : i + 2])
            t = perf_counter()
            projected = initial if i == 0 else run(i)
            quick = perf_counter() - t
            old, error, count = verify(grid, visible, ad[s], pmz[s], vocab, projected)
            controls.append((projected, quick, old, error, count))
    checked_at = perf_counter()
    checks = dict(n=amount)
    if amount:
        checks.update(
            new_s=sum(x[1] for x in controls[1:]),
            old_s=sum(x[2] for x in controls[1:]),
            largest=max(x[3] for x in controls),
            verified=sum(x[4] for x in controls),
        )
    print("controls", checks, flush=True)
    ref = [x[0] for x in controls] if controls else [initial]
    parts = []
    sizes = np.zeros((len(rows), 3), np.int64)
    digest = hashlib.sha256()
    raw = root / "raw.bin"
    begin = len(ref)
    with raw.open("xb", buffering=4 << 20) as f, ThreadPoolExecutor(max_workers=grant()) as pool:

        def results():
            yield from ref
            for j in range(begin, len(rows), 48):
                yield from pool.map(run, range(j, min(j + 48, len(rows))))

        for i, (r, sel, first, score, count, masks) in enumerate(results()):
            sizes[i] = len(score), len(sel), len(r.branch)
            packed = np.empty(len(score), ARCHIVE)
            for field, v in zip(ARCHIVE.names, (first, score, count, masks), strict=True):
                packed[field] = v
            require(f.write(packed) == packed.nbytes, "truncated composition archive")
            digest.update(packed)
            parts.append(
                (
                    r.formula,
                    r.evidence.astype(np.float32),
                    r.parent,
                    r.shift.astype(np.uint8),
                    r.branch,
                    sel.astype(np.int32),
                )
            )
            if i and i % 500 == 0:
                print("owners", i, "seconds", perf_counter() - checked_at, flush=True)
    raw_off, target_off, eq_off = np.vstack([np.zeros(3, np.int64), sizes.cumsum(0)]).T
    formula, evidence, parent, shift, branch, selected = (np.concatenate(x) for x in zip(*parts, strict=True))
    branch += np.repeat(target_off[:-1], sizes[:, 2]).astype(np.int32)
    selected = selected + np.repeat(raw_off[:-1], sizes[:, 1])
    require(
        np.array_equal(formula[branch], grid.formula[parent] + kernel.DELTA[shift])
        and np.isfinite(evidence).all()
        and np.all(width[parent] > 0)
        and (selected >= 0).all(),
        "different parent alignment",
    )
    volume = np.bincount(
        np.repeat(np.arange(len(rows)), sizes[:, 2]), weights=width[parent], minlength=len(rows)
    )
    result = dict(
        raw_off=raw_off,
        target_off=target_off,
        eq_off=eq_off,
        formula=formula,
        evidence=evidence,
        parent=parent,
        shift=shift,
        branch=branch,
        selected=selected,
    )
    report = dict(
        checks=checks,
        raw=digest.hexdigest(),
        raw_bytes=raw.stat().st_size,
        raw_count=int(raw_off[-1]),
        formula=len(formula),
        placements=int(volume.sum()),
        active=int((volume > 0).sum()),
        equations=len(parent),
        depth=np.percentile(volume, [0, 50, 90, 99, 100]).tolist(),
        warm_s=warm - start,
        control_s=checked_at - warm,
        bulk_s=perf_counter() - checked_at,
    )
    return result, report


def issue(root, stage, role, profile):
    start = perf_counter()
    rows, owners, ptr, ad, pmz, vocab, banned = inputs(role, stage)
    grid = prior.observed_search.catalogue()
    flags = np.load(
        checked(prior.prior.ISO / "flags.npy", binding(role)["flags"]), allow_pickle=False, mmap_mode="r"
    )
    width = kernel.eligibility(grid.off, grid.reps, flags, banned)
    require((width >= 0).all() and np.all(width <= grid.reps), "hidden parent")
    if profile:
        _, old = load(profile, role, "profile")
        require(
            np.array_equal(old["width"], width)
            and np.array_equal(np.sort(np.r_[old["source"], rows]), sample()),
            "wrong prior cohort",
        )
    ready = perf_counter()
    print("inputs", role, len(rows), len(pmz), ready - start, flush=True)
    arrays, report = process(root, rows, grid, width, ptr, ad, pmz, vocab, stage == "profile")
    path = root / "plan.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays, source=rows, owners=owners, width=width, banned=banned)
    return dict(
        binding=binding(role),
        stage=stage,
        profile=profile,
        sha=io.digest(path),
        owners=io.sha(owners),
        n=len(rows),
        setup_s=ready - start,
        **report,
    )


def load(pin, role, stage=None):
    stage = stage or role
    root = ROOT / stage
    doc = read_receipt(root / "receipt.json", pin)
    require(doc["binding"] == binding(role) and doc["stage"] == stage, "foreign physical projection")
    with np.load(checked(root / "plan.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


def archives(pin, role):
    doc, table = load(pin, role)
    stages = [(ROOT / role, doc, table)]
    if doc["profile"]:
        stages.insert(0, (ROOT / "profile", *load(doc["profile"], role, "profile")))
    for root, part, arrays in stages:
        raw = np.memmap(checked(root / "raw.bin", part["raw"]), dtype=ARCHIVE, mode="r")
        require(len(raw) == arrays["raw_off"][-1], "wrong raw positions")
        yield arrays["source"], arrays["width"], arrays["raw_off"], raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*ROLES, "profile"))
    parser.add_argument("--profile")
    args = parser.parse_args()
    require((args.stage == "fit") == bool(args.profile), "missing or forbidden prior")
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as scratch:
        target = Path(scratch) / "out"
        target.mkdir()
        with usage.Scope() as scope:
            report = issue(target, args.stage, "fit" if args.stage == "profile" else args.stage, args.profile)
        report.update(scope=scope.report(), process=usage.process())
        print({k: v for k, v in report.items() if k != "binding"})
        io.stamp(target / "receipt.json", report)
        target.rename(ROOT / args.stage)
