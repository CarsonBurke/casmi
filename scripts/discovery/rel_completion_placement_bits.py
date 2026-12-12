"""One certified Structure descriptor per distinct placement, with a shared price layout."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import local_contacts
from casmi.structure import digests, pickled
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent_bits as encode
from scripts.discovery import rel_bank
from scripts.discovery import rel_completion_placement_extra as extra
from scripts.discovery.refit_model_data import require

base = extra.base
law = base.law
ROOT = base.ROOT / "bits"
PINS = {
    "profile": "75d849015e2a12b7d673ada31068e82ad8c5fb075d024017abbb2deee6ea3582",
    "remaining": "9fc5c9bb3b4771c6257e26a68f87e326c70b5ba93583ae90ebdbb896889d6a9e",
    "extra": "3dc3a643f34d92d36fba24e3717fdad66e7cd9f3275fa5198f0a8357532dedcd",
}
PROFILE = 32768
WIDTH = rel_bank.WIDTH


def binding():
    return dict(
        sources=PINS,
        producer=grammar.digest(__file__),
        parent=extra.binding(),
        bank=rel_bank.RECEIPT_SHA,
        code={m.__name__: grammar.digest(m.__file__) for m in (encode, pickled, digests, local_contacts)},
    )


def collect(names):
    return [extra.load(p, names)[0] if k == "extra" else base.load(k, p, names)[0] for k, p in PINS.items()]


@njit(cache=True)
def _product(graph, recipe):
    sid, rule = recipe[0], recipe[1]
    z, e, o = base.native.native(sid, *graph)
    return law.draw(z, e, o, rule, base.tuple_handle(recipe[2:]))


@njit(cache=True, nogil=True)
def _verify(graph, recipes, first, second, public):
    match = np.ones(len(first), np.bool_)
    for t in range(len(first)):
        a = law.local.code(*_product(graph, recipes[first[t]]))
        v = base.native.native(second[t], *graph) if public else _product(graph, recipes[second[t]])
        b = law.local.code(*v)
        match[t] = len(a) > 0 and np.array_equal(a, b)
    return match


@njit(cache=True, nogil=True)
def _fingerprints(graph, recipes, skip, bits):
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros_like(counts)
    for i in range(len(recipes)):
        if skip[i]:
            continue
        z, e, o = _product(graph, recipes[i])
        encode.projection(z, e, o, bits[i], counts, touched)


def compact(items):
    """Preserve the input question order. Graph ordinals are independent of recipient annotations."""
    length = np.concatenate([x["counts"][:, 3] for x in items])
    jobs = np.concatenate([x["jobs"] for x in items])
    repeats = np.concatenate([np.diff(x["ptr"]) for x in items])
    recipe = np.empty((int(length.sum()), 6), np.int32)
    recipe[:, :2] = np.repeat(jobs, length, axis=0)
    recipe[:, 2:] = np.concatenate([x["op"] for x in items])
    keys = np.concatenate([x["digest"] for x in items])
    first, inverse = np.unique(keys, return_index=True, return_inverse=True)[1:]
    order = np.argsort(first, kind="stable")
    unique = first[order]
    indices = np.empty(len(order), np.int32)
    indices[order] = np.arange(len(order), dtype=np.int32)
    address = indices[inverse]
    question = np.repeat(np.arange(len(jobs)), repeats)
    owners = np.concatenate([x["owners"] for x in items])
    counts = length[question]
    start = np.r_[0, length.cumsum()][question]
    ptr = np.r_[0, counts.cumsum()]
    seat = np.repeat(start - ptr[:-1], counts) + np.arange(ptr[-1])
    require(
        len(address) == 3850306 and len(seat) == 3946818 and len(owners) == len(question),
        "different placement",
    )
    return dict(owners=owners, ptr=ptr, rows=address[seat]), keys[unique], unique, address, recipe


def validate(graph, recipe, first, second, public):
    def test(a):
        sl = slice(a, a + 2048)
        return _verify(graph, recipe, first[sl], second[sl], public)

    out = []
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for i in range(0, len(first), 32768):
            out.extend(pool.map(test, range(i, min(i + 32768, len(first)), 2048)))
            cache.release_random()
    return np.concatenate(out) if out else np.zeros(0, bool)


@njit(cache=True)
def triangle(rows, atom_off, atom):
    repeated = np.zeros(len(rows), np.bool_)
    for i, row in enumerate(rows):
        for j in range(atom_off[row], atom_off[row + 1]):
            if atom[j, 6] == 3:
                repeated[i] = True
                break
    return repeated


def locate(bank, graph, keys, recipe):
    store = digests.DigestStore()
    store.check()
    stop = int((bank.rep_start + np.diff(bank.off)).max())
    ids, ix = local_contacts.contacts(store.identity[:stop], keys, bits=23)
    order = np.argsort(bank.rep_start)
    g = order[np.searchsorted(bank.rep_start[order], ids, side="right") - 1]
    keep = (ids >= bank.rep_start[g]) & (ids < bank.rep_start[g] + np.diff(bank.off)[g])
    ids, ix, g = ids[keep], ix[keep], g[keep]
    same = validate(graph, recipe, ix, ids, True)
    # RDKit keeps one of three starts for a closed 3-bond path. Its
    # torsion bit can depend on atom order. Keep the proposal order for
    # every triangle even when the public projection would be available.
    ambiguous = triangle(ids, graph[0], graph[1])
    print("Projection exceptions", int(ambiguous.sum()), flush=True)
    same &= ~ambiguous
    lookup = np.full(len(keys), -1, np.int32)
    lookup[ix[same]] = (ids + bank.off[g] - bank.rep_start[g])[same]
    print("Catalogue", len(ids), same.sum(), (lookup >= 0).sum(), flush=True)
    return lookup


def index(bank, graph):
    t = perf_counter()
    axis, keys, unique, address, recipe = compact(collect(("op", "digest")))
    duplicated = unique[address] != np.arange(len(address))
    old = unique[address[duplicated]]
    new = np.flatnonzero(duplicated)
    print("Distinct", len(unique), "from", len(recipe), perf_counter() - t, flush=True)
    require(validate(graph, recipe, old, new, False).all(), "cross-parent digest collision")
    pairs = recipe[unique]
    del recipe, old, new, duplicated, address, unique
    print("Verified", perf_counter() - t, flush=True)
    lookup = locate(bank, graph, keys, pairs)
    print("Indexed", perf_counter() - t, flush=True)
    return dict(**axis, recipe=pairs, known=lookup)


def read(pin):
    doc = json.loads(checked(ROOT / "profile" / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding() and doc["stage"] == "profile", "foreign descriptor recipe")
    with np.load(checked(ROOT / "profile" / "plan.npz", doc["plan"]), allow_pickle=False) as f:
        return dict(f)


def project(root, profile):
    cols = grammar.model.store_columns()
    graph = tuple(cols[k] for k in base.COLS)
    bank, _ = rel_bank.open_bank()
    for mapped in bank.bits._data:
        cache.random_access(mapped)
    if not profile:
        x = index(bank, graph)
        np.savez(root / "plan.npz", **x)
        plan = grammar.digest(root / "plan.npz")
    else:
        x = read(profile)
        plan = profile
    recipe, known = x["recipe"], x["known"]
    lo, hi = (PROFILE, len(recipe)) if profile else (0, PROFILE)
    first_rows = np.flatnonzero(known[lo:hi] >= 0)[:4096] + lo
    prefix = (first_rows[-1] + 1) if not profile and len(first_rows) else lo
    verified = 0
    start = perf_counter()
    digest = sha256()

    def block(i):
        b = min(i + 1024, hi)
        skip = known[i:b] >= 0
        out = np.zeros((b - i, WIDTH), np.uint8)
        recompute = np.arange(i, b) < prefix if i < prefix else np.zeros(len(skip), bool)
        _fingerprints(graph, recipe[i:b], skip & ~recompute, out)
        if skip.any():
            actual = bank.bits[known[i:b][skip]]
            require(
                np.array_equal(out[skip][recompute[skip]], actual[recompute[skip]]), "stored projection drift"
            )
            out[skip] = actual
        return out, int(np.count_nonzero(skip & recompute))

    path = root / "packed.u8"
    with path.open("xb") as f, ThreadPoolExecutor(max_workers=grant()) as pool:
        for a in range(lo, hi, 16384):
            for part, count in pool.map(block, range(a, min(a + 16384, hi), 1024)):
                digest.update(part)
                f.write(part)
                verified += count
            cache.release_random()
    require(path.stat().st_size == (hi - lo) * WIDTH, "partial bit stream")
    return dict(
        fingerprints=digest.hexdigest(),
        low=lo,
        high=hi,
        verified_equal=verified,
        shared=int((known[lo:hi] >= 0).sum()),
        total=len(recipe),
        projection_s=perf_counter() - start,
        plan=plan,
    )


def run(profile):
    ROOT.mkdir(exist_ok=True)
    tag = "remaining" if profile else "profile"
    require(not (ROOT / tag).exists(), "already issued")
    with TemporaryDirectory(dir=ROOT) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            result = project(dst, profile)
        print(result, usage.process(), scope.report(), flush=True)
        grammar.stamp(
            dst / "receipt.json",
            dict(binding=binding(), stage=tag, usage=usage.process(), scope=scope.report(), **result),
        )
        dst.rename(ROOT / tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile-pin")
    run(p.parse_args().profile_pin)
