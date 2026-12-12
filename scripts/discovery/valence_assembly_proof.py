"""Verify every emitted FIT graph via its donor ports before reading outcomes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, metric, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure import certify
from casmi.structure.digests import DigestStore
from scripts.discovery import valence_assembly_audit as audit
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

DONORS = "1e50fad3ea6faa2403d2bc9b7c92955ed646ade92327f236b5d5e9ffd5271c55"
ROOT = audit.ROOT / "proof"
io = audit.va.io


@njit(cache=True)
def join(source, off, recipe):
    """Reconstruct the disjoint union first, then pair canonical open ports by rank."""
    first = int(recipe[0] < 0)
    degree = 2 - first + int(recipe[3] >= 0)
    n = m = 0
    for j in range(first, first + degree + 1):
        key = recipe[j]
        if key < 0 or key >= len(off) - 1:
            raise ValueError("invalid terminal index")
        size = source[off[key]]
        n += size
        m += off[key + 1] - off[key] - 1 - size
    labels = np.empty(n, np.int64)
    edges = np.empty((m + degree, 2), np.int64)
    kinds = np.ones(m + degree, np.int64)
    pos = edge = 0
    for j in range(degree + 1):
        key = recipe[first + j]
        lo, hi = off[key], off[key + 1]
        size = source[lo]
        used = 0
        for a in range(size):
            label = source[lo + 1 + a]
            labels[pos + a] = label % 1048576
            ports = label // 1048576
            for _ in range(ports):
                if used >= (degree if j == 0 else 1):
                    raise ValueError("extra port")
                if j == 0:
                    edges[m + used, 0] = pos + a
                else:
                    edges[m + j - 1, 1] = pos + a
                used += 1
        if used != (degree if j == 0 else 1):
            raise ValueError("uncovered port")
        for b in range(lo + 1 + size, hi):
            code = source[b]
            pair, kind = code // certify.BOND_LABELS, code % certify.BOND_LABELS
            u, v = pair // size, pair % size
            if not (0 <= u < v < size and 1 <= kind <= 4):
                raise ValueError("malformed rooted edge")
            edges[edge, 0] = pos + u
            edges[edge, 1] = pos + v
            kinds[edge] = kind
            edge += 1
        pos += size
    return labels, edges, kinds


@njit(cache=True, nogil=True)
def project(source, ptr, recipes, exposed, off, identities, lo, hi):
    for g in range(lo, hi):
        labels, edges, kinds = join(source, ptr, recipes[g])
        csr = certify.csr_of(len(labels), edges, kinds)
        exact = certify.certificate(labels, *csr)
        code = exposed[off[g] : off[g + 1]]
        if not len(exact) or len(exact) != len(code) or not np.array_equal(exact, code):
            raise ValueError("recipe failed full certificate equality")
        # The public native graph ignores redundant ring and aromaticity bits.
        native = labels & (io.RING - 1)
        if (native != labels).any():
            exact = certify.certificate(native, *csr)
        skel = certify.skeleton_certificate(labels & 255, edges)
        if not len(exact) or not len(skel):
            raise ValueError("refused native or skeleton certificate")
        identities[g, 0], identities[g, 1] = certify.digest(exact), certify.digest(skel)


def authenticate(tape, who, archive, market, depth=256):
    n = len(who)
    who2, recipe, maker = tape["who"], tape["recipe"], tape["maker"]
    ptr, graphs = tape["off"], tape["data"]
    refs, price = tape["refs"], tape["price"]
    count = len(recipe)
    require(
        np.array_equal(who, who2)
        and count > 0
        and all(x.dtype.kind == "i" for x in (refs, recipe, graphs, ptr))
        and maker.dtype.kind in "iu"
        and price.dtype == np.float32
        and graphs.dtype == np.int32
        and graphs.ndim == 1
        and recipe.shape == (count, 4)
        and maker.shape == (count, 2)
        and ptr.shape == (count + 1,)
        and ptr[0] == 0
        and ptr[-1] == len(graphs)
        and (ptr[1:] > ptr[:-1]).all()
        and refs.shape == price.shape == (n, 2, depth),
        "different recipe or recipient axes",
    )
    valid = refs >= 0
    require(
        (refs >= -1).all()
        and (refs < count).all()
        and not (valid[:, :, 1:] & ~valid[:, :, :-1]).any()
        and np.isfinite(price[valid]).all()
        and np.isneginf(price[~valid]).all(),
        "invalid proposal or price",
    )
    ix, arm, _ = np.where(valid)
    flat = refs[valid]
    route = archive["route"][who]
    require(
        np.bincount(flat, minlength=count).all()
        and np.array_equal(maker[flat, 0], route[ix])
        and np.array_equal(maker[flat, 1], arm)
        and np.array_equal(maker[:, 1], recipe[:, 0] >= 0)
        and (recipe >= -1).all()
        and (recipe < len(archive["off"]) - 1).all()
        and (recipe[:, 1:3] >= 0).all()
        and not ((recipe[:, 0] < 0) & (recipe[:, 3] >= 0)).any(),
        "unexposed or crossed route and arm",
    )
    lookup = np.full(len(archive["off"]) - 1, -1, dtype=np.int32)
    lookup[market["keys"]] = np.arange(len(market["keys"]))
    sizes = archive["data"][archive["off"][:-1]]
    require(
        not ((recipe[:, 0] < 0) & (sizes[recipe[:, 1:3]].min(1) < 3)).any(),
        "direct terminal too small",
    )
    formulas = np.zeros((count, 16), np.int16)
    uses = np.zeros((2, 2), np.int64)
    for column, part in enumerate(recipe.T):
        keep = np.flatnonzero(part >= 0)
        slots = lookup[part[keep]]
        role = maker[keep, 0]
        arity = 2 + (recipe[keep, 3] >= 0) if column == 0 else 1
        require(
            (slots >= 0).all()
            and (market["counts"][role, slots] > 0).all()
            and (market["inventory"][slots, -1] == 0).all()
            and (market["arity"][slots] == arity).all(),
            "foreign, charged or incorrectly rooted component",
        )
        formulas[keep] += market["inventory"][slots, :16]
        np.add.at(uses, (role, maker[keep, 1]), 1)
    target = archive["formula"][who]
    for i in range(0, len(flat), 65536):
        span = slice(i, i + 65536)
        require(np.array_equal(formulas[flat[span]], target[ix[span]]), "assembly formula mismatch")
    return dict(
        references=valid.sum((0, 2)).tolist(),
        degrees=np.bincount(1 + (recipe[:, 0] >= 0).astype(int) + (recipe[:, 3] >= 0)).tolist(),
        owners=valid.any(2).sum(0).tolist(),
        recipes=count,
        donor_terms=uses.tolist(),
    )


def project_all(tape, source):
    n = len(tape["recipe"])
    values = np.zeros((n, 2), np.uint64)

    def part(i):
        project(
            source["data"],
            source["off"],
            tape["recipe"],
            tape["data"],
            tape["off"],
            values,
            i,
            min(n, i + 1024),
        )

    part(0)
    with ThreadPoolExecutor(grant()) as pool:
        list(pool.map(part, range(1024, n, 1024)))
    require(values.all(), "missing projected identity")
    return values


def load_tape(pin):
    from scripts.discovery import valence_assembly_issue as issue

    tape = issue.load(pin)
    if "recipe" not in tape:
        tape = dict(tape, recipe=tape["recipes"])
    return tape


def binding(pin):
    from scripts.discovery import valence_assembly_issue as issue

    return dict(
        release=pin,
        issuer=io.digest(issue.__file__),
        verifier=io.digest(__file__),
        donors=DONORS,
        upstream=audit.binding(),
        certificate=io.digest(certify.__file__),
        role="fit",
        allow_evaluation=False,
        allow_promotion=False,
    )


def load(proof, release):
    doc = read_receipt(ROOT / "receipt.json", proof)
    require(doc["binding"] == binding(release), "foreign assembly proof")
    with np.load(checked(ROOT / "identity.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f)


def positions(keys, query, keep):
    """Join same-owner identifiers, including all queries competing for one key."""
    order = np.argsort(keys, axis=1)
    sorted_keys = np.take_along_axis(keys, order, axis=1)
    answer = np.full(query.shape, -1, np.int32)
    for row, line in enumerate(sorted_keys):
        idx = np.minimum(np.searchsorted(line, query[row]), len(line) - 1)
        hit = keep[row] & (query[row] != 0) & (query[row] == line[idx])
        answer[row, hit] = order[row, idx[hit]]
    return answer


def overlap(tape, values, menu):
    store = DigestStore()
    store.check()
    sid = menu.sid[tape["who"]]
    scores = menu.scores[tape["who"]]
    alive = sid >= 0
    native = np.zeros(sid.shape, np.uint64)
    skeleton = np.zeros(sid.shape, np.uint64)
    n, s = store.identity, store.skeleton
    cache.random_access(n)
    cache.random_access(s)
    native[alive], skeleton[alive] = n[sid[alive]], s[sid[alive]]
    cache.release_random()
    refs = tape["refs"].reshape(len(sid), -1)
    valid = refs >= 0
    hit = positions(native, values[refs, 0], valid)
    possible = positions(skeleton, values[refs, 1], valid)
    owner, col = np.where(hit >= 0)
    public = scores[owner, hit[owner, col]]
    generated = tape["price"].reshape(refs.shape)[owner, col]
    absdiff = np.abs(generated - public)
    _, tied = metric.place(generated, public)
    require(
        skeleton[alive].all() and (possible[owner, col] >= 0).all(),
        "native public graphs without matching skeleton",
    )
    summary = dict(
        contacts=len(owner),
        bitwise=int((absdiff == 0).sum()),
        outside_ties=int((~tied).sum()),
        max_abs=float(absdiff.max(initial=0)),
        median=float(np.median(absdiff)) if len(absdiff) else None,
        missing_native=int((native[alive] == 0).sum()),
        possible=int((possible >= 0).sum()),
    )
    return dict(values=values, native=native, skeleton=skeleton), summary


def issue(pin, out):
    start = perf_counter()
    proof = read_receipt(audit.ROOT / "donors.json", DONORS)
    require(proof["binding"] == audit.binding(), "unverified donor lineage")
    tape = load_tape(pin)
    who, q = audit.recipients()
    bank = audit.va.load(audit.bank.ARCHIVE)
    menu, _ = audit.population(bank)
    require(
        q == proof["queries"] and io.sha(menu.owners[who]) == proof["owners"],
        "different recipient projection",
    )
    checks = authenticate(tape, who, bank, audit.bank.load(audit.BANK))
    print(checks, flush=True)
    ready = perf_counter()
    values = project_all(tape, bank)
    projected = perf_counter()
    arrays, counts = overlap(tape, values, menu)
    path = out / "identity.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return dict(
        binding=binding(pin),
        physical=checks,
        coverage=counts,
        sha=io.digest(path),
        setup_s=ready - start,
        projection_s=projected - ready,
        save_s=perf_counter() - projected,
    )


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("release")
    pin = p.parse_args().release
    with TemporaryDirectory(dir=audit.ROOT) as tmp:
        folder = Path(tmp) / "out"
        folder.mkdir()
        with usage.Scope() as scope:
            doc = issue(pin, folder)
        doc.update(usage=usage.process(), scope=scope.report())
        print({k: v for k, v in doc.items() if k != "binding"})
        io.stamp(folder / "receipt.json", doc)
        folder.rename(ROOT)


if __name__ == "__main__":
    main()
