"""Issue blind portfolios with one projection per distinct complete graph across both arms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.certify import BOND_LABELS, digest
from scripts.discovery import inverse_writer as io
from scripts.discovery import unified_graphs
from scripts.discovery import valence_assembly_graph as g
from scripts.discovery import valence_assembly_search as s
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

SOURCES = "15e7c8ff5d1d900a44abd51dd3c0cbbb6d29ae18d563f232fd679d51aca38112"
ROOT = s.caps.va.ROOT / "graphs"
ROTATIONS = np.array(list(permutations((1, 2, 3))), np.int64)[[0, 2, 1, 3, 4, 5]]
K = 256
ARMS = ("direct", "star")


def binding():
    return dict(
        offer=SOURCES,
        policy=s.binding(),
        issuer=io.digest(__file__),
        arms=list(ARMS),
        k=K,
        allow_evaluation=False,
        allow_promotion=False,
        role="fit",
    )


def load(pin, stage, bits=False):
    root = ROOT / stage
    meta = read_receipt(root / "receipt.json", pin)
    require(meta["binding"] == binding() and meta["stage"] == stage, "foreign drawing inventory")
    with np.load(checked(root / "proof.npz", meta["proof"]), allow_pickle=False) as f:
        matrix = dict(f)
    if bits:
        path = checked(root / "bits", meta["bits"])
        matrix["bits"] = np.memmap(path, mode="c", dtype=np.uint8).reshape(meta["unique"], g.WIDTH)
    else:
        matrix["data"] = np.memmap(checked(root / "data", meta["data"]), mode="r", dtype="<i4")
        require(matrix["off"][-1] == len(matrix["data"]), "incomplete graph proof")
    return matrix


@njit(cache=True)
def _insert(data, off, offers, cursor, arm, mode, recipes, keys, lengths, tags, i):
    orientations = (1, 2, 6)[mode]
    while cursor[mode] < len(offers) * orientations:
        j, move = divmod(cursor[mode], orientations)
        cursor[mode] += 1
        original = offers[j]
        if original[1] < 0:
            cursor[mode] = len(offers) * orientations
            break
        recipe = original.copy()
        repeated = False
        for u in range(3):
            pos = ROTATIONS[move, u]
            recipe[u + 1] = original[pos]
            for v in range(u):
                if ROTATIONS[move, v] > pos and recipe[v + 1] == recipe[u + 1]:
                    repeated = True
        if repeated:
            continue
        z, e, o = g.assemble(data, off, recipe)
        code = g.exact(z, e, o)
        n = len(code)
        if n > keys.shape[2]:
            raise ValueError("unexpected graph width")
        tag = digest(code)
        seen = False
        for k in range(i):
            if tags[arm, k] == tag and n == lengths[arm, k] and np.array_equal(keys[arm, k, :n], code):
                seen = True
                break
        if not seen:
            keys[arm, i, :n] = code
            lengths[arm, i] = n
            recipes[arm, i] = recipe
            tags[arm, i] = tag
            return True
    return False


@njit(cache=True, nogil=True)
def draw(data, off, direct, paired, triple, n, budget):
    cursor = np.zeros(3, np.int32)
    recipes = np.full((2, budget, 4), -1, np.int32)
    tags = np.empty((2, budget), np.uint64)
    keys = np.empty((2, budget, 4 * n + 1), np.int32)
    lengths = np.zeros((2, budget), np.int32)
    for i in range(budget):
        if not _insert(data, off, direct, cursor, 0, 0, recipes, keys, lengths, tags, i):
            break
    for i in range(budget):
        mode = 2 if i % 3 == 2 else 1
        added = False
        for k in range(2):
            m = mode if k == 0 else 3 - mode
            offers = paired if m == 1 else triple
            if _insert(data, off, offers, cursor, 1, m, recipes, keys, lengths, tags, i):
                added = True
                break
        if not added:
            break
    return lengths, keys, recipes


@njit(cache=True, nogil=True)
def project(archive, off):
    """Descriptor traversal in canonical order is independent of the generating recipe."""
    out = np.zeros((len(off) - 1, g.WIDTH), np.uint8)
    counts = np.zeros(g.descriptor.p.FP_DIM, np.int64)
    touched = np.empty_like(counts)
    for j in range(len(out)):
        key = archive[off[j] : off[j + 1]]
        n = key[0]
        z = key[1 : n + 1].astype(np.int64)
        edges = key[n + 1 :]
        e = np.empty((len(edges), 2), np.int64)
        o = np.empty(len(edges), np.int64)
        for i, t in enumerate(edges):
            edge = t // BOND_LABELS
            e[i, 0], e[i, 1] = edge // n, edge % n
            o[i] = t % BOND_LABELS
        g.descriptor.encode(z, e, o, out[j], counts, touched)
    return out


def group(items, book, plan, a):
    by_key = {}
    by_route = {}
    recipes = []
    refs = np.full((len(items), 2, K), -1, np.int32)
    proofs = []
    n = int(a["formula"][plan["who"][items[0]]].sum() - a["formula"][plan["who"][items[0]], 1])
    for j, i in enumerate(items):
        lengths, keys, path = draw(
            a["data"], a["off"], book["direct"][i], book["paired"][i], book["triple"][i], n, K
        )
        route = plan["role"][i]
        for arm in range(2):
            for k in range(np.count_nonzero(lengths[arm])):
                key = keys[arm, k, : lengths[arm, k]].tobytes()
                address = by_key.setdefault(key, len(by_key))
                job = by_route.setdefault((route, arm, address), len(by_route))
                if job == len(recipes):
                    recipes.append(path[arm, k].copy())
                    proofs.append(key)
                refs[j, arm, k] = job
    offsets = np.r_[0, np.fromiter((len(k) // 4 for k in by_key), np.int64, len(by_key)).cumsum()]
    packed = project(np.frombuffer(b"".join(by_key), np.int32), offsets)
    maker = np.array(list(by_route), np.int32).reshape(-1, 3)
    result = dict(
        recipe=np.array(recipes, np.int32).reshape(-1, 4),
        maker=maker[:, :2].astype(np.int8),
        feature=maker[:, 2].copy(),
        length=np.array([len(k) // 4 for k in proofs], np.int32),
    )
    return items, result, refs, b"".join(proofs), packed


def run(root, previous):
    t = perf_counter()
    book = s.load(SOURCES)
    plan, _ = s.caps.load(s.price.PLAN)
    table = s.caps.va.load(s.caps.market.ARCHIVE)
    require(np.array_equal(book["rows"], np.arange(len(plan["who"]))), "misaligned jobs")
    profile = s.sample(plan)
    if previous:
        sample_receipt = read_receipt(ROOT / "sample" / "receipt.json", previous)
        require(
            sample_receipt["binding"] == binding() and sample_receipt["rows"] == io.sha(profile),
            "unexpected projection profile",
        )
        rows = np.setdiff1d(book["rows"], profile)
    else:
        rows = profile
    ordered = rows[np.argsort(plan["target"][rows], kind="stable")]
    groups = np.split(ordered, np.flatnonzero(np.diff(plan["target"][ordered])) + 1)
    # Longest groups first. No physical identity crosses a composition boundary.
    groups.sort(key=len, reverse=True)
    threads = grant()
    ready = perf_counter()
    results = {name: [] for name in ("maker", "recipe", "feature", "length")}
    refs = np.full((len(plan["who"]), 2, K), -1, np.int32)
    count = total = 0
    tasks = ((items, book, plan, table) for items in groups)
    with (
        (root / "data").open("xb") as data,
        (root / "bits").open("xb") as bits,
        ThreadPoolExecutor(threads) as pool,
    ):
        for items, values, loc, key, packed in unified_graphs.bounded(pool, tasks, group, 2 * threads + 1):
            refs[items] = np.where(loc >= 0, count + loc, -1)
            values["feature"] += total
            for k, v in values.items():
                results[k].append(v)
            count += len(values["feature"])
            total += len(packed)
            data.write(key)
            packed.tofile(bits)
    end = perf_counter()
    metadata = {k: np.concatenate(v) for k, v in results.items()}
    metadata["off"] = np.r_[0, metadata.pop("length").cumsum()]
    require(
        (root / "data").stat().st_size == 4 * metadata["off"][-1]
        and (root / "bits").stat().st_size == total * g.WIDTH,
        "partial drawings",
    )
    np.savez(root / "proof.npz", **metadata, refs=refs[rows], rows=rows)
    sizes = (refs[rows] >= 0).sum(2)
    return dict(
        binding=binding(),
        previous=previous,
        stage="rest" if previous else "sample",
        rows=io.sha(rows),
        n=len(rows),
        proof=io.digest(root / "proof.npz"),
        bits=io.digest(root / "bits"),
        data=io.digest(root / "data"),
        counts=sizes.sum(0).tolist(),
        short=(sizes < K).sum(0).tolist(),
        empty=(sizes == 0).sum(0).tolist(),
        pairs=count,
        unique=total,
        setup_s=ready - t,
        build_s=end - ready,
        seal_s=perf_counter() - end,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile")
    prior = p.parse_args().profile
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as folder:
        root = Path(folder) / "release"
        root.mkdir()
        with usage.Scope() as scope:
            doc = run(root, prior)
        doc.update(scope=scope.report(), usage=usage.process())
        print({k: v for k, v in doc.items() if k != "binding"})
        io.stamp(root / "receipt.json", doc)
        root.rename(ROOT / doc["stage"])
