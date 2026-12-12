"""Fit-only blind placement expansion. Reuse all existing physical donor/operator rosters."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_branch as law
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_placement_bits as prior
from scripts.discovery import unified_graphs
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_branch_20261212")
STRIDE = 64
STEP = 512


def binding(pin):
    from scripts.discovery import novel_full_sources

    return dict(
        producer=grammar.digest(__file__),
        role="fit",
        measured_sources=pin,
        supplier=grammar.digest(novel_full_sources.__file__),
        geometry=prior.binding(),
        policy=dict(unit="parent,operator", stride=STRIDE),
        law=grammar.digest(law.__file__),
        parent=grammar.digest(law.law.__file__),
        allow_evaluation=False,
        allow_promotion=False,
    )


def receipt(tag, pin):
    doc = json.loads(checked(ROOT / tag / "receipt.json", pin).read_bytes())
    require(
        doc["binding"] == binding(doc["binding"]["measured_sources"]) and doc["stage"] == tag,
        "foreign branch issue",
    )
    return doc


def sources(pin):
    from scripts.discovery import novel_full_sources

    _, h = novel_full_sources.load(pin, role="fit")
    require(
        len(h["who"]) == 3329
        and np.isin(h["owner"], h["who"]).all()
        and (h["owner"] < 70902).all()
        and (h["owner"] >= 0).all(),
        "unapproved observations",
    )
    return h


def previous(layout):
    """Lookup by physical parent and operation only, independently of query assignment."""
    sid = layout["sid"].astype(np.int64)
    key = sid * law.N_RULE + layout["rule"]
    order = np.argsort(key)
    ordered = key[order]
    require((ordered[1:] > ordered[:-1]).all(), "repeated physical operator")
    all_edges = []
    all_rows = []
    all_stats = []
    for extra in prior.collect(("op", "digest")):
        jobs = extra["jobs"]
        active = np.flatnonzero(jobs[:, 1] >= 0)
        code = jobs[active, 0].astype(np.int64) * law.N_RULE + jobs[active, 1]
        pos = np.searchsorted(ordered, code).clip(max=len(key) - 1)
        live = ordered[pos] == code
        if not live.any():
            continue
        current = active[live]
        all_edges.append(order[pos[live]])
        lengths = extra["counts"][:, 3]
        start = np.r_[0, lengths.cumsum()]
        size = lengths[current]
        target = np.r_[0, size.cumsum()]
        lookup = np.repeat(start[current] - target[:-1], size) + np.arange(target[-1])
        handles = law.encode_numpy(extra["op"][lookup])
        all_rows.append(np.column_stack((extra["digest"][lookup], handles)))
        all_stats.append(extra["counts"][current][:, (0, 2, 3)])
    if not all_edges:
        return np.zeros(0, np.int32), np.zeros((0, 3), np.int32), np.zeros((0, 2), np.uint64)
    old = np.concatenate(all_edges).astype(np.int32)
    require(len(np.unique(old)) == len(old), "duplicate cached rosters")
    return old, np.concatenate(all_stats), np.concatenate(all_rows)


def read_plan(meta):
    with np.load(checked(ROOT / "profile" / "layout.npz", meta["plan"]), allow_pickle=False) as f:
        return dict(f)


def payload(meta):
    root = ROOT / meta["stage"]
    with np.load(checked(root / "rows.npz", meta["rows"]), allow_pickle=False) as f:
        entries = dict(f)
    path = checked(root / "products", meta["products"])
    data = np.memmap(path, dtype="<u8", mode="r").reshape(-1, 2)
    require(len(data) == entries["stats"][:, 2].sum(), "incomplete product tape")
    return entries, data


def warm(layout, graph, old, stats, data):
    if not len(old):
        return 0
    ix = np.linspace(0, len(old) - 1, min(256, len(old)), dtype=int)
    q, values = law.batch(layout["sid"][old[ix]], layout["rule"][old[ix]], graph)
    ptr = np.r_[0, stats[:, 2].cumsum()]
    start = np.r_[0, q[:, 2].cumsum()]
    row = np.repeat(ptr[ix] - start[:-1], q[:, 2]) + np.arange(start[-1])
    require(np.array_equal(q, stats[ix]) and np.array_equal(values, data[row]), "held operator drift")
    return len(ix)


def produce(root, pin, pilot):
    t = perf_counter()
    plan = root / "layout.npz"
    if pilot is None:
        h = sources(pin)
        layout = law.plan(h["owner"], h["sid"], h["shift"])
        del h
        old, stats, cache_rows = previous(layout)
        np.savez(plan, **layout)
        plan_digest = grammar.digest(plan)
        # A deterministic census over mass-ordered blocks, leaving all remaining
        # operator rosters completely disjoint from this projection.
        selected = (layout["sid"] // 1024) % STRIDE == 17
        selected[old] = False
    else:
        p = receipt("profile", pilot)
        require(p["binding"] == binding(pin), "different donor exposure")
        layout = read_plan(p)
        plan_digest = p["plan"]
        entries, _ = payload(p)
        selected = np.ones(len(layout["sid"]), bool)
        selected[entries["index"]] = False
        old = np.zeros(0, np.int32)
        stats = np.zeros((0, 3), np.int32)
        cache_rows = np.zeros((0, 2), np.uint64)
    index = np.r_[old, np.flatnonzero(selected)].astype("<i4")
    n = len(index)
    require(n > len(old), "no new physical rosters")
    sizes = np.zeros((n, 3), "<i4")
    sizes[: len(old)] = stats
    contacts = np.bincount(layout["group"], minlength=len(selected))
    table = grammar.model.store_columns()
    graph = tuple(table[k] for k in prior.base.COLS)
    ready = perf_counter()
    verified = warm(layout, graph, old, stats, cache_rows)
    cache.release_random()
    start = perf_counter()

    def draw(i):
        ix = index[i : i + STEP]
        sid = layout["sid"][ix]
        require(not table["status"][sid].any(), "unsupported native drawing")
        return law.batch(sid, layout["rule"][ix], graph)

    digest = sha256()
    done = len(old)
    nworkers = grant()
    jobs = ((i,) for i in range(done, n, STEP))
    with (
        (root / "products").open("xb", buffering=4 << 20) as f,
        ThreadPoolExecutor(max_workers=nworkers) as pool,
    ):
        digest.update(cache_rows)
        f.write(cache_rows)
        advanced = done
        for counts, data in unified_graphs.bounded(pool, jobs, draw, 4 * nworkers):
            sizes[done : done + len(counts)] = counts
            digest.update(data)
            f.write(data)
            done += len(counts)
            if done - advanced >= 16384:
                cache.release_random()
                advanced = done
            if (done - len(old)) % (512 * STEP) == 0:
                print(done, int(sizes[:done, 2].sum()), perf_counter() - start, flush=True)
        require(done == n and f.tell() == 16 * sizes[:, 2].sum(), "incomplete operator stream")
    elapsed = perf_counter() - start
    np.savez(root / "rows.npz", index=index, stats=sizes)
    z = sizes[len(old) :, 2]
    metrics = dict(
        physical=len(layout["sid"]),
        total_exposures=len(layout["group"]),
        visited=n,
        exposure=int(contacts[index].sum()),
        active=int((sizes[:, 2] > 0).sum()),
        reused=len(old),
        checked=verified,
        reused_products=len(cache_rows),
        distinct=int(sizes[:, 2].sum()),
        assigned=int(contacts[index] @ sizes[:, 2].astype(np.int64)),
        actions=int(sizes[:, 0].sum()),
        refused=int(sizes[:, 1].sum()),
        fresh_max=int(z.max()),
        setup_s=ready - t,
        warm_s=start - ready,
        stream_s=elapsed,
    )
    print(metrics, flush=True)
    return dict(
        plan=plan_digest, rows=grammar.digest(root / "rows.npz"), products=digest.hexdigest(), metrics=metrics
    )


def run(pin, pilot):
    tag = "remaining" if pilot else "profile"
    ROOT.mkdir(exist_ok=True)
    require(not (ROOT / tag).exists(), "existing issuance")
    with TemporaryDirectory(dir=ROOT) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            result = produce(dst, pin, pilot)
        grammar.stamp(
            dst / "receipt.json",
            dict(
                binding=binding(pin),
                stage=tag,
                previous=pilot,
                usage=usage.process(),
                scope=scope.report(),
                **result,
            ),
        )
        dst.rename(ROOT / tag)
    print(usage.process(), scope.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    parser.add_argument("--profile-pin")
    args = parser.parse_args()
    run(args.pin, args.profile_pin)
