"""Missing absolute terms for the one-choice questions, using already scored recipients first."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_branch_partition as prices
from scripts.discovery import unified_graphs
from scripts.discovery.refit_model_data import require

inputs = prices.inputs
schedule = inputs.schedule
saved = inputs.saved
TILE = inputs.TILE
ROOT = inputs.ROOT / "single"


def binding():
    return dict(
        producer=grammar.digest(__file__),
        pricing=prices.binding(),
        allow_evaluation=False,
        allow_promotion=False,
    )


def load(pin):
    doc = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding() and doc["stage"] == "single", "wrong absolute input")
    with np.load(checked(ROOT / "axes.npz", doc["axes"]), allow_pickle=False) as f:
        return doc, dict(f)


@njit(cache=True, nogil=True)
def lookup(g, u, ptr, recipients, slot):
    """Representative conditional position for each existing graph and observation, or −1."""
    found = np.full(len(g), -1, np.int32)
    marker = np.full(len(recipients), -1, np.int32)
    for i, graph in enumerate(g):
        for j in range(ptr[graph], ptr[graph + 1]):
            if recipients[j] == u[i]:
                marker[j] = i
                break
    for position, recipient in enumerate(slot):
        if recipient >= 0 and marker[recipient] >= 0:
            found[marker[recipient]] = position
    return found


def pairs(plan, table, mapping):
    questions = np.flatnonzero(np.diff(plan["question"]) == 1).astype(np.int32)
    graph = mapping["index"][table.start[questions]]
    owner = plan["owner"][questions]
    require(np.all((owner >= 0) & (owner < 65536)), "unknown owner")
    key = graph.astype(np.int64) * 65536 + owner
    _, row, inverse = np.unique(key, return_index=True, return_inverse=True)
    g, user = graph[row], owner[row]
    earlier = lookup(g, user, plan["ptr"], plan["recipients"], plan["slot"])
    held = np.flatnonzero(earlier >= 0).astype(np.int32)
    seat = earlier[held]
    question = np.searchsorted(plan["question"], seat, side="right") - 1
    require(
        np.array_equal(user[held], plan["owner"][question])
        and np.array_equal(
            g[held], mapping["index"][table.start[question] + seat - plan["question"][question]]
        ),
        "wrong conditional representative",
    )
    axes = dict(
        who=plan["who"],
        questions=questions,
        inverse=inverse.astype(np.int32),
        reused=held,
        position=seat,
        source=question.astype(np.int32),
    )
    return axes, g, user, np.flatnonzero(earlier < 0).astype(np.int32)


def previous(rows, prior, g, user, who):
    old = schedule.prior.read(inputs.identity.held.PROFILE)
    known = prior[g[rows]]
    graph, counts = np.unique(known[known >= 0], return_counts=True)
    take = np.flatnonzero(known >= 0)
    keys = np.argsort(known[take], kind="stable")
    selected = rows[take[keys]]
    ids = np.full(len(old["recipe"]), -1, np.int32)
    ids[graph] = np.arange(len(graph), dtype=np.int32)
    owner = np.full(70902, -1, np.int16)
    owner[who] = np.arange(len(who))
    previous_owner = np.repeat(owner[old["owners"]], np.diff(old["ptr"]))
    measured = schedule.law.reuse(ids[old["rows"]], previous_owner, np.r_[0, counts.cumsum()], user[selected])
    ix = np.flatnonzero(measured >= 0)
    return selected[ix], measured[ix]


def active_descriptors(ids, bits, cells):
    """Sparse extraction from both immutable tile sets without recreating their descriptors."""
    if not len(ids):
        return 0
    tile = ids // TILE
    used = 0
    workers = grant()
    for name, pin in (("profile", prices.pilot.PROFILE), ("remaining", prices.FEATURES)):
        doc = inputs.read(name, pin)
        meta = inputs.metadata(doc)
        keys, here, offset = np.intersect1d(meta["tile"], np.unique(tile), return_indices=True)
        require((np.unique(tile)[offset] == keys).all(), "missing source tile")
        with (
            (inputs.ROOT / name / "channels").open("rb") as f,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):

            def gather(k, meta=meta):
                key = meta["tile"][k]
                lo, hi = np.searchsorted(tile, [key, key + 1])
                x, _ = inputs.unpack(meta, f.fileno(), k)
                return cells[lo:hi], x[ids[lo:hi] % TILE]

            for target, x in unified_graphs.bounded(pool, ((k,) for k in here), gather, 2 * workers):
                bits[target] = x
                used += len(x)
    require(used == len(ids), "earlier stream incomplete")
    return used


def cache_rows(mapping, graph, active):
    earlier = mapping["previous"][graph]
    published = mapping["compact"][graph]
    published[earlier >= 0] = -1
    loc = np.searchsorted(active, graph)
    old = (loc < len(active)) & (active[loc.clip(max=len(active) - 1)] == graph)
    selector = np.flatnonzero((earlier >= 0) | (published >= 0) | old)
    address = np.full(len(graph), -1, np.int32)
    address[selector] = np.arange(len(selector), dtype=np.int32)
    bits = np.zeros((len(selector), schedule.prior.WIDTH), dtype=np.uint8)
    if (earlier >= 0).any():
        saved.attach(bits, earlier[selector])
    if (published >= 0).any():
        saved.catalogue(bits, published[selector])
    restore = np.flatnonzero(old & (earlier < 0) & (published < 0))
    copied = active_descriptors(loc[restore], bits, address[restore])
    require(bits.any(1).all(), "empty reused descriptor")
    return address, bits, copied


def layout():
    _, plan = schedule.load(saved.PLAN)
    x = inputs.identity.release.load(schedule.PRODUCTS)
    _, mapping = inputs.identity.load(schedule.IDENTITY)
    mapping["previous"][plan["triangles"]] = -1
    axes, g, user, missing = pairs(plan, x, mapping)
    active = plan["active"]
    del x, plan
    old, positions = previous(missing, mapping["previous"], g, user, axes["who"])
    fresh = np.setdiff1d(missing, old, assume_unique=True)
    require(len(g) == len(axes["reused"]) + len(old) + len(fresh), "unresolved rows")
    graph, counts = np.unique(g[fresh], return_counts=True)
    require(np.all(np.diff(g[fresh]) >= 0), "changed grouping")
    parent, moves = mapping["parent"][graph], mapping["action"][graph]
    for name in tuple(mapping):
        if name not in ("previous", "compact"):
            del mapping[name]
    address, bits, copies = cache_rows(mapping, graph, active)
    del mapping, active
    obs = saved.earlier(positions) if len(old) else np.empty((0, 56), np.float32)
    axes.update(
        earlier=old,
        obs=obs,
        users=user,
        fresh=fresh,
        recipients=user[fresh],
        ptr=np.r_[0, counts.cumsum()].astype(np.int32),
    )
    return axes, parent, moves, address, bits, copies


def issue(dst):
    start = perf_counter()
    axes, parent, moves, address, bits, copies = layout()
    print("planned", len(parent), len(axes["fresh"]), len(bits), copies, perf_counter() - start, flush=True)
    np.savez(dst / "axes.npz", **axes)
    columns = grammar.model.store_columns()
    graph = tuple(columns[k] for k in inputs.base.COLS)
    observed = inputs.base.rel_ions.load_fit()
    require(grammar.sha(observed.owners) == inputs.base.binding()["owner"], "other authority")
    peaks = np.ascontiguousarray(observed.values[axes["who"]])
    del observed
    reference = inputs.index(peaks, inputs.ions.match.carriers())
    ready = perf_counter()

    def tile(k):
        lo = k * TILE
        hi = min(len(parent), lo + TILE)
        x, v = inputs.produce(
            parent[lo:hi],
            moves[lo:hi],
            address[lo:hi],
            axes["ptr"][lo : hi + 1],
            axes["recipients"],
            peaks,
            reference,
            graph,
            bits,
            False,
        )
        require(np.isfinite(v).all() and x.any(1).all(), "invalid physical measurements")
        raw = np.concatenate((x.ravel(), v.view(np.uint8).ravel()))
        blob = pa.Codec("zstd", compression_level=1).compress(raw)
        return len(x), len(v), blob, sha256(blob).digest()

    tiles = (len(parent) + TILE - 1) // TILE
    signatures, storage = [], []
    n = grant()
    with (dst / "channels").open("xb") as f, ThreadPoolExecutor(max_workers=n) as pool:
        for k, (a, b, blob, sig) in enumerate(
            unified_graphs.bounded(pool, ((k,) for k in range(tiles)), tile, 2 * n)
        ):
            storage.append((f.tell(), len(blob), a, b))
            signatures.append(sig)
            require(f.write(blob) == len(blob), "truncated singleton descriptor")
            if k % 16 == 15:
                cache.release_random()
    file = dst / "tiles.npz"
    np.savez(
        file,
        tile=np.arange(tiles),
        storage=np.asarray(storage, np.int64),
        sha=np.frombuffer(b"".join(signatures), np.uint8).reshape(-1, 32),
    )
    return dict(
        stage="single",
        tiles=grammar.digest(file),
        axes=grammar.digest(dst / "axes.npz"),
        written=(dst / "channels").stat().st_size,
        selected=tiles,
        questions=len(axes["questions"]),
        distinct=len(axes["users"]),
        reused=len(axes["reused"]),
        previous=len(axes["earlier"]),
        graphs=len(parent),
        cached=len(bits),
        streamed=copies,
        measurements=len(axes["fresh"]),
        setup_s=ready - start,
        project_s=perf_counter() - ready,
    )


if __name__ == "__main__":
    require(not ROOT.exists(), "prior singleton issue")
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            stats = issue(dst)
        grammar.stamp(
            dst / "receipt.json",
            dict(binding=binding(), **stats, usage=usage.process(), scope=scope.report()),
        )
        dst.rename(ROOT)
    print(stats, usage.process(), scope.report())
