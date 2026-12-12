"""Exact training-only nearest isomers, then a common uniform tail per formula."""

from __future__ import annotations

import hashlib
import json
import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import process_time

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.fingerprint_bits import _bits, _popcount
from scripts.discovery import isomer_support as uniform
from scripts.discovery import isomer_support_issue as old
from scripts.discovery import panel_nested, refit_structure
from scripts.discovery.refit_catalogue_build import Projection, require, sha

H = 16
DOMAIN = b"casmi.isomer-hard-support.tail.v1/"
BASE_CODE = "2e6f22333f55e43ff396388f09896e501c50c92c5b15c18a87f14486311e3fe6"


def _inputs():
    require(sha(Path(old.__file__)) == BASE_CODE, "changed exclusion producer")
    bank = uniform.load()
    inputs, rows, labels, binding = old._inputs()
    require(
        binding == old.BINDING == bank.binding
        and all(np.array_equal(v, getattr(bank, k)) for k, v in inputs.items()),
        "changed fit projection",
    )
    native_off = np.r_[np.int64(0), bank.native.cumsum()]
    layout = dict(group=bank.group, rep_start=bank.rep_start, off=native_off)
    forbidden, stat = old._exclude(layout, rows, labels)
    require(stat["excluded_sha256"] == old.EXCLUDED_SHA and not stat["unknown"], "changed fitting witnesses")
    excluded = np.searchsorted(forbidden, native_off)
    require(np.array_equal(np.diff(excluded), bank.native - bank.population), "changed eligible populations")
    groups = np.searchsorted(native_off, forbidden, side="right") - 1
    local = forbidden - native_off[groups]
    require(not np.isin(bank.address, bank.rep_start[groups] + local).any(), "old sample includes positive")
    structure = refit_structure.load().for_fit(panel_nested.Plan().fit_rows((0,)), teacher=(0,))
    require(np.array_equal(structure.owners, bank.owners), "changed positive bit axis")
    return bank, np.ascontiguousarray(structure.morgan).view("<u8"), local, excluded, structure.bits


@njit(inline="always")
def _intersection(x, y):
    count = np.uint64(0)
    for k in range(32):
        count += _popcount(x[k] & y[k])
    return np.int64(count)


@njit(nogil=True, cache=True)
def _rank(fp, anchors, owners, lo, n, forbidden, near, scores, counts):
    """Native representatives arrive sorted. Earlier addresses win exact rational ties."""
    sizes = np.empty(n, np.int32)
    for j in range(n):
        sizes[j] = _bits(fp[lo + j])
        if not sizes[j]:
            raise ValueError("empty native fingerprint")
    for skip in forbidden:
        sizes[skip] = 0
    for i in owners:
        anchor = anchors[i]
        a = np.int64(_bits(anchor))
        if a <= 0:
            raise ValueError("empty training fingerprint")
        for j in range(n):
            b = sizes[j]
            if b == 0:
                continue
            common = _intersection(anchor, fp[lo + j])
            union = a + b - common
            counts[i, 0] += int(20 * common >= 13 * union)
            counts[i, 1] += int(5 * common >= 4 * union)
            s = common / union
            if s <= scores[i, H - 1]:
                continue
            p = H - 1
            while p > 0 and s > scores[i, p - 1]:
                near[i, p] = near[i, p - 1]
                scores[i, p] = scores[i, p - 1]
                p -= 1
            near[i, p] = lo + j
            scores[i, p] = s


def _rank_groups(projection, bank, anchors, local, excluded, profile=False):
    owners = np.argsort(bank.group, kind="stable")
    axis = np.r_[np.int64(0), np.bincount(bank.group).cumsum()]
    near = np.full((len(owners), H), -1, np.int64)
    scores = np.full(near.shape, -1.0, np.float64)
    counts = np.zeros((len(owners), 2), np.int32)
    fp = np.asarray(projection.fp)
    order = np.argsort(bank.rep_start)
    require(
        np.all(bank.rep_start >= 0)
        and np.all(bank.rep_start[order][1:] >= (bank.rep_start + bank.native)[order][:-1])
        and (bank.rep_start + bank.native).max() <= len(fp),
        "overlapping catalogue intervals",
    )
    # Touch only a bounded span per work queue, then release those source pages.
    blocks = bank.rep_start[order] // 1_000_000
    todo = np.split(order, np.flatnonzero(np.diff(blocks)) + 1)
    if profile:
        mid = len(todo) // 2
        todo = todo[mid : mid + 3]

    def visit(g):
        _rank(
            fp,
            anchors,
            owners[axis[g] : axis[g + 1]],
            bank.rep_start[g],
            bank.native[g],
            local[excluded[g] : excluded[g + 1]],
            near,
            scores,
            counts,
        )

    # Compile once at the first real group, before releasing work to the pool.
    first = todo[0][0]
    visit(first)
    t = process_time()
    with ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
        for part in todo:
            list(pool.map(visit, (g for g in part if g != first)))
            projection.fp._mmap.madvise(mmap.MADV_DONTNEED)
    ids = np.concatenate(todo)
    used = np.isin(bank.group, ids)
    require(
        np.array_equal((near[used] >= 0).sum(1), np.minimum(H, bank.population[bank.group[used]])),
        "incomplete hard coverage",
    )
    print(
        json.dumps(
            dict(
                profile=profile,
                groups=len(ids),
                owners=int(used.sum()),
                comparisons=int(bank.population[bank.group[used]].sum()),
                warm_cpu_s=process_time() - t,
            )
        ),
        flush=True,
    )
    return near, scores, counts, owners, axis, ids


def _select(formula, old_rows, nearest, scores, population):
    """One nomination per owner at each rank. Ignore duplicate identities across nominations."""
    h = min(H, population)
    require(
        len(old_rows) == min(32, population) and nearest.shape == scores.shape and nearest.shape[1] == H,
        "changed group budget",
    )
    if not h:
        return old_rows.copy()
    rank = np.tile(np.arange(H), len(nearest))
    cand = nearest.ravel()
    keys = np.lexsort((cand, -scores.ravel(), rank))
    ordered = cand[keys]
    ordered = ordered[ordered >= 0]
    distinct = np.unique(ordered, return_index=True)[1]
    hard = ordered[np.sort(distinct)[:h]]
    require(len(hard) == h, "insufficient hard nominations")
    remaining = old_rows[~np.isin(old_rows, hard)]
    t = len(old_rows) - h
    require(len(remaining) >= t, "insufficient tail")
    if len(remaining) > t:
        word = hashlib.sha256(DOMAIN + np.asarray(formula, dtype="<i2").tobytes()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(word, "little")))
        remaining = np.sort(rng.choice(remaining, size=t, replace=False))
    return np.concatenate([hard, remaining])


def profile():
    bank, anchors, local, excluded, fit_bits = _inputs()
    projection = Projection(profile=True)
    near, scores, _, owners, axis, ids = _rank_groups(
        projection, bank, anchors, local, excluded, profile=True
    )
    sample = np.concatenate([np.arange(bank.off[g], bank.off[g + 1]) for g in ids])
    require(
        np.array_equal(projection.fp[bank.address[sample]].view(np.uint8), bank.bits[sample, :256]),
        "uniform fingerprint orientation",
    )
    # Independent dense arithmetic on all eligible alternatives of several complete formulas.
    checks = 0
    for g in ids[:: max(1, len(ids) // 8)]:
        i = owners[axis[g]]
        rows = bank.rep_start[g] + np.delete(np.arange(bank.native[g]), local[excluded[g] : excluded[g + 1]])
        bits = projection.fp[rows]
        ratio = np.bitwise_count(bits & anchors[i]).sum(1) / np.bitwise_count(bits | anchors[i]).sum(1)
        ix = np.argsort(-ratio, kind="stable")[:H]
        require(
            np.array_equal(rows[ix], near[i, : len(ix)]) and np.array_equal(ratio[ix], scores[i, : len(ix)]),
            "nearest parity",
        )
        checks += len(rows)
    print(dict(verified=checks, matched_uniform=len(sample)), flush=True)


def layout(bank, nearest, scores, owners, axis):
    address = np.empty_like(bank.address)
    hard_count = np.minimum(H, bank.population).astype("<i4")
    correction = np.zeros(len(address), "<f4")
    for g, m in enumerate(bank.population):
        start, stop = bank.off[g : g + 2]
        current = bank.address[start:stop]
        pos = owners[axis[g] : axis[g + 1]]
        address[start:stop] = _select(bank.formula[g], current, nearest[pos], scores[pos], m)
        first = start + hard_count[g]
        if first < stop:
            correction[first:stop] = np.log((m - hard_count[g]) / (stop - first))
    order = np.argsort(bank.address)
    ix = np.minimum(np.searchsorted(bank.address[order], address), len(order) - 1)
    route = order[ix].astype("<i4")
    new = bank.address[route] != address
    delta = np.sort(address[new])
    route[new] = -1 - np.searchsorted(delta, address[new])
    require(np.all(np.diff(delta) > 0), "duplicate fresh address")
    return dict(address=address, route=route, hard_count=hard_count, log_weight=correction, delta=delta)


@njit(cache=True)
def _exposure(anchors, group, off, route, old_bits, new_bits):
    counts = np.zeros((len(group), 2), np.int32)
    best = np.full(len(group), -1.0, np.float64)
    for i, g in enumerate(group):
        a = anchors[i]
        p = np.int64(_bits(a))
        for j in range(off[g], off[g + 1]):
            code = route[j]
            b = old_bits[code] if code >= 0 else new_bits[-1 - code]
            common = _intersection(a, b)
            union = p + np.int64(_bits(b)) - common
            counts[i, 0] += int(20 * common >= 13 * union)
            counts[i, 1] += int(5 * common >= 4 * union)
            best[i] = max(best[i], common / union)
    return counts, best


def summary(anchors, bank, layout, fresh, best, all_counts, fit_bits):
    original = np.asarray(bank.bits).view("<u8")[:, :32]
    added = np.asarray(fresh).view("<u8")[:, :32]
    old_count, old_best = _exposure(
        anchors, bank.group, bank.off, np.arange(len(bank.address), dtype=np.int32), original, added
    )
    new_count, new_best = _exposure(anchors, bank.group, bank.off, layout["route"], original, added)
    require(
        (old_count <= all_counts).all()
        and (new_count <= all_counts).all()
        and (old_best <= best).all()
        and (new_best <= best).all(),
        "inconsistent nearest exposure",
    )
    possible = best >= 0
    exact = 0
    for i in np.flatnonzero(new_best == 1):
        g = bank.group[i]
        for code in layout["route"][bank.off[g] : bank.off[g + 1]]:
            row = bank.bits[code] if code >= 0 else fresh[-1 - code]
            if np.array_equal(row, fit_bits[i]):
                exact += 1
                break
    report = dict(
        available=int(possible.sum()),
        uniform_maximum=int((possible & (old_best == best)).sum()),
        mixed_maximum=int((possible & (new_best == best)).sum()),
        uniform_mean=float(old_best[possible].mean()),
        mixed_mean=float(new_best[possible].mean()),
        eligible_mean=float(best[possible].mean()),
        mixed_morgan_ties=int((new_best == 1).sum()),
        mixed_full_ties=exact,
    )
    for k, name in enumerate(("at65", "at80")):
        a, b, c = all_counts[:, k], old_count[:, k], new_count[:, k]
        report[name] = dict(
            eligible=int((a > 0).sum()),
            uniform=int((b > 0).sum()),
            mixed=int((c > 0).sum()),
            gained=int(((b == 0) & (c > 0)).sum()),
            lost=int(((b > 0) & (c == 0)).sum()),
            eligible_pairs=int(a.sum()),
            uniform_pairs=int(b.sum()),
            mixed_pairs=int(c.sum()),
            unseen_owners=int(((a > 0) & (c == 0)).sum()),
            owners_with_unseen_rivals=int((a > c).sum()),
            unseen_pairs=int((a - c).sum()),
        )
    return report


ROOT = Path("data/tmp/isomer_hard_support_20261211")


def issue():
    from tempfile import TemporaryDirectory

    require(not ROOT.exists() and not ROOT.is_symlink(), "existing hard support")
    bank, anchors, local, excluded, fit_bits = _inputs()
    projection = Projection()
    near, scores, counts, owners, axis, _ = _rank_groups(projection, bank, anchors, local, excluded)
    data = layout(bank, near, scores, owners, axis)
    print(dict(fresh=len(data["delta"]), reused=len(bank.address) - len(data["delta"])), flush=True)
    for source in (projection.fp, projection.db, projection.inverse, projection.ids):
        source._mmap.madvise(mmap.MADV_RANDOM)
    bits = projection.project(data["delta"])
    source_bytes = sum(projection.manifest["files"][k]["bytes"] for k in projection.checked)
    del projection
    evidence = summary(anchors, bank, data, bits, scores[:, 0], counts, fit_bits)
    print(json.dumps(evidence), flush=True)
    with TemporaryDirectory(dir=ROOT.parent, prefix=".isomer-hard-") as folder:
        stage = Path(folder)
        path = stage / "delta.u8"
        with path.open("xb") as f:
            require(f.write(bits) == bits.nbytes, "short bit stream")
        path.chmod(0o400)
        digest = hashlib.sha256(bits).hexdigest()
        require(sha(path) == digest, "changed packed deltas")
        np.savez(stage / "layout.npz", **data)
        proof = dict(
            schema="casmi.train.isomer-hard.v1",
            uniform=uniform.RECEIPT_SHA,
            excluded=old.EXCLUDED_SHA,
            issuer=sha(Path(__file__)),
            uniform_issuer=BASE_CODE,
            protocol=DOMAIN.decode(),
            hard=H,
            alternatives=uniform.K,
            source_bytes=source_bytes,
            delta=digest,
            layout=sha(stage / "layout.npz"),
            fresh=len(bits),
            evidence=evidence,
            allow_evaluation=False,
            allow_promotion=False,
        )
        raw = (json.dumps(proof, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
        (stage / "receipt.json").write_bytes(raw)
        stage.rename(ROOT)
    return dict(
        receipt=hashlib.sha256(raw).hexdigest(),
        delta=digest,
        bytes=sum(p.stat().st_size for p in ROOT.iterdir()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    print(json.dumps(dict(**result, process=usage.process(), usage=scope.report())))
