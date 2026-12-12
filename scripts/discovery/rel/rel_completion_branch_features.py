"""Stream shared candidate fingerprints, topology and physical matches for full conditional issuance."""

import argparse
import json
import os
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
from casmi.inverse import completion_branch_features as fast
from casmi.structure.certify import csr_of
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_branch_cache as saved
from scripts.discovery import unified_graphs
from scripts.discovery.refit_model_data import require

schedule = saved.schedule
identity = schedule.identity
base = schedule.prior.base
ions = base.ions
CACHE = "5e9151cbfef9a08baf7aec4cfed5037453e74c4767991ce7b718e5aeb6b85ecb"
PARITY = "fd6b3067d8224db7f2d2493c1cc5c0abf3fb182773623d9a248f2dd851fd0e6f"
ROOT = schedule.ROOT.parent / "features"
TILE = 8192
STRIDE = 96
WIDTH = base.law.CHEMISTRY + ions.WIDTH


def binding():
    return dict(
        producer=grammar.digest(__file__),
        parent=saved.binding(),
        previous=CACHE,
        parity=PARITY,
        projection=grammar.digest(fast.__file__),
        tile=TILE,
        stride=STRIDE,
        allow_promotion=False,
        allow_evaluation=False,
    )


def read(stage, pin):
    doc = json.loads(checked(ROOT / stage / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding() and doc["stage"] == stage, "different feature issuer")
    return doc


def metadata(doc):
    root = ROOT / doc["stage"]
    with np.load(checked(root / "tiles.npz", doc["tiles"]), allow_pickle=False) as f:
        return dict(f)


def read_axes(doc):
    require(doc["stage"] == "profile", "layout belongs to the profile")
    with np.load(checked(ROOT / "profile" / "axes.npz", doc["axes"]), allow_pickle=False) as f:
        return dict(f)


@njit(cache=True, nogil=True)
def index(peaks, carriers):
    n = len(peaks)
    cap = ions.match.PEAKS * 2 * (2 * ions.match.TRANSFER + 1)
    heads = np.empty((n, 2, ions.match.BINS), np.int32)
    links = np.empty((n, cap * 12, 2), np.int32)
    metadata = np.empty((n, cap, 5), np.int16)
    keys = np.empty((n, cap, 3), np.float64)
    for i in range(n):
        ions.match._index(peaks[i], carriers, heads[i], links[i], metadata[i], keys[i])
    return heads, links, metadata, keys, carriers


@njit(cache=True, nogil=True)
def produce(parent, action, old, ptr, users, peaks, ref, graph, cached, check):
    bits = np.zeros((len(parent), schedule.prior.WIDTH), np.uint8)
    values = np.zeros((ptr[-1] - ptr[0], WIDTH), np.float32)
    counts = np.zeros(fast.p.FP_DIM, np.int64)
    touched = np.zeros_like(counts)
    heads, links, metadata, keys, carriers = ref
    for i in range(len(parent)):
        z, e, o = identity.ids.draw(parent[i], action[i], graph)
        adj = csr_of(len(z), e, np.arange(len(e)))
        j = old[i]
        if j < 0 or check:
            fast.emit(z, e, o, adj, bits[i], counts, touched)
        if j >= 0:
            if check and not np.array_equal(bits[i], cached[j]):
                raise ValueError("descriptor cache parity")
            bits[i] = cached[j]
        first = ptr[i] - ptr[0]
        base.law.topology(z, e, o, adj, values[first, :24])
        inventory = ions.tree(z, e, o, adj)
        for k in range(ptr[i], ptr[i + 1]):
            a = k - ptr[0]
            if a > first:
                values[a, :24] = values[first, :24]
            y = users[k]
            receiver = (heads[y], links[y], metadata[y], keys[y], carriers)
            ions.measure(inventory, receiver, peaks[y], values[a, 24:])
    return bits, values


def prepare(dst, profile):
    _, plan = schedule.load(saved.PLAN)
    live, ptr, who = plan["active"], plan["ptr"], plan["who"]
    if profile:
        axes = read_axes(profile)
        proof = profile["axes"]
    else:
        fresh = plan["previous"] < 0
        low = np.empty(len(fresh) + 1, np.int32)
        low[0] = 0
        np.cumsum(fresh, dtype=np.int32, out=low[1:])
        p = np.r_[0, (low[ptr[live + 1]] - low[ptr[live]]).cumsum()].astype(np.int32)
        require((np.diff(p) > 0).all() and p[-1] == low[-1], "unassigned measurement")
        axes = dict(ptr=p, recipients=plan["recipients"][fresh], who=who)
        del low
        np.savez(dst / "axes.npz", **axes)
        proof = grammar.digest(dst / "axes.npz")
    require(np.array_equal(axes["who"], who) and len(live) + 1 == len(axes["ptr"]), "changed owner route")
    old = np.full(len(live), -1, np.int32)
    slot = np.searchsorted(live, plan["cached"])
    require(np.array_equal(live[slot], plan["cached"]), "unknown cached graph")
    old[slot] = np.arange(len(slot), dtype=np.int32)
    del plan, ptr
    _, a = identity.load(schedule.IDENTITY)
    parent, action = a["parent"][live], a["action"][live]
    del a
    _, saved_rows = saved.load(CACHE)
    kernels = grammar.model.store_columns()
    graph = tuple(kernels[k] for k in base.COLS)
    observed = base.rel_ions.load_fit()
    require(grammar.sha(observed.owners) == base.binding()["owner"], "changed measurement authority")
    peaks = np.ascontiguousarray(observed.values[who])
    del observed
    reference = index(peaks, ions.match.carriers())
    return axes, proof, parent, action, old, peaks, reference, graph, saved_rows["bits"]


def unpack(meta, fd, k):
    pos, size, n, m = meta["storage"][k]
    data = os.pread(fd, int(size), int(pos))
    require(sha256(data).digest() == meta["sha"][k].tobytes(), "changed physical tile")
    z = pa.Codec("zstd").decompress(data, int(n * schedule.prior.WIDTH + m * WIDTH * 4))
    x = np.frombuffer(z, np.uint8, n * schedule.prior.WIDTH).reshape(-1, schedule.prior.WIDTH)
    v = np.frombuffer(z, np.float32, m * WIDTH, n * schedule.prior.WIDTH).reshape(-1, WIDTH)
    return x, v


def project(dst, earlier):
    begin = perf_counter()
    profile = read("profile", earlier) if earlier else None
    parity = json.loads(checked(ROOT.parent / "projection.json", PARITY).read_bytes())
    require(parity["features"] == grammar.digest(fast.__file__), "unverified descriptor")
    axes, proof, sid, moves, old, peaks, ref, graph, cached = prepare(dst, profile)
    tiles = np.arange((len(sid) + TILE - 1) // TILE, dtype=np.int32)
    mask = tiles % STRIDE == STRIDE // 2
    if earlier:
        require(np.array_equal(metadata(profile)["tile"], tiles[mask]), "overlapping placements")
    chosen = tiles[~mask if earlier else mask]
    ready = perf_counter()

    def tile(k):
        start = perf_counter()
        lo = int(k) * TILE
        hi = min(len(sid), lo + TILE)
        region = slice(lo, hi)
        x, values = produce(
            sid[region],
            moves[region],
            old[region],
            axes["ptr"][lo : hi + 1],
            axes["recipients"],
            peaks,
            ref,
            graph,
            cached,
            profile is None,
        )
        done = perf_counter()
        entries = int((old[region] >= 0).sum())
        require(np.isfinite(values).all() and x.any(1).all(), "invalid graph measurements")
        raw = np.concatenate((x.ravel(), values.view(np.uint8).ravel()))
        blob = pa.Codec("zstd", compression_level=1).compress(raw)
        if not earlier:
            check = np.frombuffer(pa.Codec("zstd").decompress(blob, len(raw)), np.uint8)
            require(np.array_equal(raw, check), "feature codec error")
        return len(x), len(values), entries, blob, sha256(blob).digest(), done - start, perf_counter() - done

    first = tile(chosen[0])
    warm = perf_counter()
    n = grant()
    storage = []
    signatures = []
    compute = codec = copies = 0
    with (
        (dst / "channels").open("xb", buffering=4 << 20) as stream,
        ThreadPoolExecutor(max_workers=n) as workers,
    ):

        def parts():
            yield first
            yield from unified_graphs.bounded(workers, ((k,) for k in chosen[1:]), tile, 2 * n)

        for i, (rows, votes, reuse, blob, digest, cpu, coding) in enumerate(parts()):
            storage.append((stream.tell(), len(blob), rows, votes))
            signatures.append(digest)
            require(stream.write(blob) == len(blob), "feature stream incomplete")
            compute += cpu
            codec += coding
            copies += reuse
            if i % 16 == 15:
                cache.release_random()
            if i % 256 == 255:
                print(i + 1, stream.tell(), perf_counter() - warm, flush=True)
    storage = np.asarray(storage, dtype=np.int64)
    path = dst / "tiles.npz"
    np.savez(
        path, tile=chosen, storage=storage, sha=np.frombuffer(b"".join(signatures), np.uint8).reshape(-1, 32)
    )
    return dict(
        axes=proof,
        tiles=grammar.digest(path),
        graphs=int(storage[:, 2].sum()),
        measurements=int(storage[:, 3].sum()),
        reused=copies,
        written=int(storage[:, 1].sum()),
        selected=len(chosen),
        total=len(tiles),
        setup_s=ready - begin,
        first_s=warm - ready,
        stream_s=perf_counter() - warm,
        tile_work_s=compute,
        tile_coding_s=codec,
    )


def run(pilot):
    tag = "remaining" if pilot else "profile"
    ROOT.mkdir(exist_ok=True)
    require(not (ROOT / tag).exists(), "prior physical read")
    with TemporaryDirectory(dir=ROOT) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            stats = project(dst, pilot)
        grammar.stamp(
            dst / "receipt.json",
            dict(
                binding=binding(),
                stage=tag,
                previous=pilot,
                **stats,
                scope=scope.report(),
                usage=usage.process(),
            ),
        )
        dst.rename(ROOT / tag)
    print(stats, usage.process(), scope.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-pin")
    run(parser.parse_args().profile_pin)
