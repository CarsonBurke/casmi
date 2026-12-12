"""Exact stable nearest analogue parents, streaming one verified inventory."""

import hashlib
import json
import mmap
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.fingerprint_bits import _bits, _popcount
from casmi.inverse.observed_search import exclusions
from scripts.discovery import guided_fit_plan as plan
from scripts.discovery.refit_model_data import digest, require

ROOT = plan.ROOT
PIN = "2b46ff50910389ace00ea5bc7432c83e2eda9603d3b42833a520b1a36f311e89"
KEEP = 16
io = plan.blind.io


@njit(nogil=True, cache=True)
def search(fp, offset, lo, hi, banned, targets, ref, bits, sids, sims):
    count = np.empty(hi - lo, np.int32)
    for j in range(lo, hi):
        count[j - lo] = _bits(fp[j - offset])
    for j in banned:
        if lo <= j < hi:
            count[j - lo] = 0
    for row in targets:
        a = ref[row]
        size = _bits(bits[row])
        top = sims[row]
        idx = sids[row]
        for j in range(lo, hi):
            if j == a or not count[j - lo]:
                continue
            u = fp[j - offset]
            inter = np.uint64(0)
            for k in range(32):
                inter += _popcount(bits[row, k] & u[k])
            sim = np.float32(inter / (size + count[j - lo] - inter))
            if sim <= top[-1]:
                continue
            k = len(top) - 1
            while k > 0 and sim > top[k - 1]:
                idx[k] = idx[k - 1]
                top[k] = top[k - 1]
                k -= 1
            idx[k] = j
            top[k] = sim


def issue(scope):
    doc = json.loads(checked(ROOT / "plan.json", PIN).read_bytes())
    require(
        doc["program"] == digest(plan.__file__) and plan.cat.PINS == doc["pins"] and not doc["promotion"],
        "changed plan",
    )
    x = io.load(ROOT / "plan.npz", doc["payload"])
    path = plan.cat.ISO / "fp.npy"
    off, rep = map(plan.cat._read, ["group_off", "group_rep"])
    fp = np.load(path, mmap_mode="r")
    require(fp.shape == (off[-1], 32) and fp.dtype == np.uint64, "packed layout")
    refs = np.repeat(x.ref.ravel(), len(plan.LAWS))
    ids, inv = np.unique(x.ref.ravel(), return_inverse=True)
    fp._mmap.madvise(mmap.MADV_RANDOM)
    gathered = fp[ids]
    head = fp.offset
    del fp
    bits = gathered[np.repeat(inv, len(plan.LAWS))]
    g = x.groups.ravel()
    rows = np.flatnonzero(g >= 0)
    rows = rows[g[rows].argsort()]
    unique, ptr = np.unique(g[rows], return_index=True)
    ptr = np.r_[ptr, len(rows)]
    banned = exclusions([])
    sids = np.full((len(g), KEEP), -1, np.int32)
    sims = np.full((len(g), KEEP), -1, np.float32)
    # Precompile without a search; workers write to disjoint request rows.
    buf = np.empty((1 << 20, 32), np.uint64)
    search(buf, 0, 0, 0, banned, rows[:0], refs, bits, sids, sims)
    start = perf_counter()
    checksum = hashlib.sha256()

    def task(i):
        j = unique[i]
        a = int(off[j])
        b = a + int(rep[j])
        for lo in range(ptr[i], ptr[i + 1], 32):
            shard = rows[lo : min(lo + 32, ptr[i + 1])]
            search(buf, left, a, b, banned, shard, refs, bits, sids, sims)

    with ThreadPoolExecutor(max_workers=grant()) as pool, path.open("rb") as f:
        checksum.update(f.read(head))
        left = k = 0
        while left < off[-1]:
            last = np.searchsorted(off, left + len(buf), side="right") - 1
            right = int(off[last])
            require(right > left, "oversized group")
            run = buf[: right - left]
            require(f.readinto(run) == run.nbytes, "truncated")
            checksum.update(run)
            a, b = np.searchsorted(ids, [left, right])
            require(np.array_equal(gathered[a:b], run[ids[a:b] - left]), "reference chain")
            end = np.searchsorted(unique, last)
            list(pool.map(task, range(k, end)))
            left, k = right, end
            if last == len(off) - 1 or (left % 8388608) < len(buf):
                print(left, k, perf_counter() - start, flush=True)
        require(
            not f.read(1) and k == len(unique) and checksum.hexdigest() == plan.cat.PINS["fp"],
            "changed inventory",
        )
    require(
        not np.isin(sids, banned).any()
        and not (sids == refs[:, None]).any()
        and (sims[:, 1:] <= sims[:, :-1]).all(),
        "invalid order",
    )
    shape = (*x.groups.shape, KEEP)
    survey = {
        k: np.percentile(sims.reshape(shape)[:, :, j, 0], [10, 25, 50, 75, 90]).tolist()
        for j, k in enumerate(plan.LAWS)
    }
    print(survey, flush=True)
    payload = io.save(
        ROOT / "nearest.npz", ref=x.ref, groups=x.groups, sid=sids.reshape(shape), sim=sims.reshape(shape)
    )
    io.publish(
        ROOT / "nearest.json",
        scope,
        program=digest(__file__),
        plan=PIN,
        payload=payload,
        banned=banned.tolist(),
        survey=survey,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
