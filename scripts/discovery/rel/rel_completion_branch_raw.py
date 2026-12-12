"""Unfitted product terms in exact observed owner and graph order for joint estimation."""

import json
import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import novel_site_mix as mix
from scripts.discovery import rel_completion_branch_single as single
from scripts.discovery import unified_graphs
from scripts.discovery.refit_model_data import require

inputs = single.inputs
ROOT = inputs.ROOT.parent / "ordered"
SINGLE = "085e97b346cbbdcab61d82b0e2582014db11d392da2269e0c77ad1a9997006f6"
TOPOLOGY = (
    "degree_ge_3",
    "degree_ge_4",
    "degree_1",
    "ring_degree_ge_3",
    "hetero_h",
    "oxygen_h",
    "nitrogen_h",
    "terminal_c",
    "nonaromatic_c_h0",
    "hetero_hetero_bond",
    "identical_hetero_bond",
    "same_double_bond",
    "nitrogen_oxygen_bond",
    "ring_boundary",
    "aromatic_boundary",
    "aromatic_single_bridge",
    "edge_degree_product_sum",
    "c_hetero_ge_2",
    "c_hetero_ge_3",
    "aromatic_with_hetero_neighbor",
    "carbonyl",
    "carbonyl_hetero_ge_2",
    "h_with_hetero_neighbor",
    "ring_h",
)
INVENTORY = ("log1p_bridges", "log1p_bridge_pairs")
POWER = tuple(
    f"{depth}_{weight}_{term}"
    for depth in ("k1", "k2")
    for weight in ("power", "count")
    for term in ("direct", "loss", "joint", "h0", "h1", "proton")
)
NAMES = TOPOLOGY + INVENTORY + POWER


def binding():
    return dict(
        producer=grammar.digest(__file__),
        source=single.binding(),
        single=SINGLE,
        axis=mix.PHYSICAL,
        nomination=mix.physical.binding(),
        names=list(NAMES),
        allow_promotion=False,
        allow_evaluation=False,
    )


def load(pin):
    """FP32 per graph, in 40678 order. The frozen 40290 fit scales columns 26:50 by 20."""
    doc = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(), "different legal graph features")
    x = np.memmap(checked(ROOT / "observed", doc["sha"]), mode="r", dtype="<f4")
    require(x.size == doc["rows"] * len(NAMES), "incomplete physical feature table")
    return doc, x.reshape(doc["rows"], len(NAMES))


@njit(cache=True, nogil=True)
def route(begin, physical, code, ptr, slot, questions, inverse, user, singleton, reused, seat):
    """Map each unique graph to its actual originating physical measurement exactly once."""
    lookup = np.full(len(ptr) - 1, -1, np.int32)
    lookup[questions] = inverse
    main = np.full(user, -1, np.int32)
    other = np.full(singleton, -1, np.int32)
    for i, q in enumerate(physical):
        width = ptr[q + 1] - ptr[q]
        if width != begin[i + 1] - begin[i] or width <= 0:
            raise ValueError("incomplete action")
        for j in range(width):
            g = code[begin[i] + j]
            a = slot[ptr[q] + j]
            if width == 1:
                b = lookup[q]
                if a != -1 or b < 0 or (other[b] >= 0 and other[b] != g):
                    raise ValueError("singleton identity conflict")
                other[b] = g
            else:
                if a < 0 or (main[a] >= 0 and main[a] != g):
                    raise ValueError("physical identity conflict")
                main[a] = g
    for j, v in enumerate(reused):
        if other[v] < 0:
            continue
        a = slot[seat[j]]
        if a < 0 or (main[a] >= 0 and main[a] != other[v]):
            raise ValueError("cross-roster identity conflict")
        main[a] = other[v]
        other[v] = -1
    return main, other


def axes():
    doc, q = mix.physical.load(mix.PHYSICAL)
    singleton, s = single.load(SINGLE)
    _, plan = inputs.schedule.load(inputs.saved.PLAN)
    main, extra = route(
        q["offsets"],
        q["physical"],
        q["code"],
        plan["question"],
        plan["slot"],
        s["questions"],
        s["inverse"],
        len(plan["recipients"]),
        len(s["users"]),
        s["reused"],
        s["position"],
    )
    rows = len(q["global_id"])
    require(
        rows == doc["graphs"] and np.array_equal(plan["who"], s["who"]),
        "unaligned physical owners",
    )
    del q
    seen = np.zeros(rows, np.uint8)
    for v in (main, extra):
        selected = v[v >= 0]
        require(selected.max() < rows, "destination overflow")
        np.add.at(seen, selected, 1)
    require((seen == 1).all(), "missing or duplicate graph assignment")
    previous = plan["previous"] >= 0
    del plan
    _, cache = inputs.saved.load(inputs.CACHE)
    require(np.array_equal(cache["select"], np.flatnonzero(previous)), "earlier order")
    pilot = inputs.read("profile", single.prices.pilot.PROFILE)
    rest = inputs.read("remaining", single.prices.FEATURES)
    source = inputs.read_axes(pilot)
    require(pilot["axes"] == rest["axes"] and np.array_equal(source["who"], s["who"]), "measured order")
    old = np.r_[main[previous], extra[s["earlier"]]]
    earlier = np.concatenate((cache["obs"][:, 6:], s["obs"][:, 6:]))
    return (
        rows,
        old,
        earlier,
        (
            ((pilot, rest), source["ptr"], main[~previous]),
            ((singleton,), s["ptr"], extra[s["fresh"]]),
        ),
    )


def transform(x):
    v = np.empty_like(x)
    v[:, :24] = x[:, :24]
    v[:, 24:26] = np.log1p(x[:, -2:])
    v[:, 26:] = x[:, 24:-2]
    return v


def decode(fd, meta, ptr, targets, i):
    start = int(meta["tile"][i]) * inputs.TILE
    _, _, n, m = meta["storage"][i]
    lo, hi = ptr[start], ptr[start + n]
    require(hi - lo == m, "graph measurements drift")
    dest = targets[lo:hi]
    live = dest >= 0
    if not live.any():
        return dest[live], np.empty((0, len(NAMES)), np.float32)
    _, v = inputs.unpack(meta, fd, i)
    return dest[live], transform(v[live])


def collect(out, docs, ptr, targets):
    n = grant()
    total = 0
    require(int(ptr[-1]) == len(targets), "incomplete physical features")
    for doc in docs:
        meta = inputs.metadata(doc)
        with (
            (inputs.ROOT / doc["stage"] / "channels").open("rb") as f,
            ThreadPoolExecutor(max_workers=n) as pool,
        ):
            jobs = ((f.fileno(), meta, ptr, targets, i) for i in range(len(meta["tile"])))
            for k, (ix, v) in enumerate(unified_graphs.bounded(pool, jobs, decode, 2 * n)):
                out[ix] = v
                total += len(ix)
                if k % 256 == 255:
                    out._mmap.madvise(mmap.MADV_DONTNEED)
    require(total == int((targets >= 0).sum()), "omitted source tile")
    return total


def issue(dst):
    begin = perf_counter()
    rows, old, earlier, streams = axes()
    ready = perf_counter()
    path = dst / "observed"
    out = np.memmap(path, mode="w+", dtype="<f4", shape=(rows, len(NAMES)))
    counts = [collect(out, *chunk) for chunk in streams]
    live = old >= 0
    out[old[live]] = earlier[live]
    out.flush()
    del out
    require(sum(counts) + live.sum() == rows, "unfilled evidence row")
    built = perf_counter()
    digest = grammar.digest(path)
    return dict(
        sha=digest,
        rows=rows,
        physical=counts[0],
        deterministic=counts[1],
        earlier=int(live.sum()),
        size=path.stat().st_size,
        route_s=ready - begin,
        collect_s=built - ready,
        hash_s=perf_counter() - built,
    )


if __name__ == "__main__":
    require(not ROOT.exists(), "existing raw evidence")
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        root = Path(folder) / "release"
        root.mkdir()
        with usage.Scope() as scope:
            stats = issue(root)
        grammar.stamp(
            root / "receipt.json",
            dict(binding=binding(), **stats, usage=usage.process(), scope=scope.report()),
        )
        root.rename(ROOT)
    print(stats, usage.process(), scope.report())
