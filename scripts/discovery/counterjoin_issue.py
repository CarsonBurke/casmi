"""Build signed reciprocal products and reject contradictory examples before release."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.structure import certify
from scripts.discovery import counterjoin_pairs as pair
from scripts.discovery import counterjoin_vocab as vocab
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery.frontier_real import require

ROOT = vocab.ROOT


@njit(cache=True, nogil=True)
def unique_products(keys, length, first, last):
    physical = np.zeros(len(first), np.uint64)
    skeleton = np.zeros_like(physical)
    for i in range(len(first)):
        a, b = first[i], last[i]
        atom, edges, order = bits.stitch(keys[a, : length[a]], keys[b, : length[b]])
        cert = certify.certificate(atom & (grammar.RING - 1), *certify.csr_of(len(atom), edges, order))
        skel = certify.skeleton_certificate(atom & 255, edges)
        if len(cert) and len(skel):
            physical[i] = certify.digest(cert)
            skeleton[i] = certify.digest(skel)
    return physical, skeleton


@njit(cache=True)
def hashes(values):
    """Conservative collisions can only remove examples, never admit an equal prefix."""
    out = np.empty(len(values), np.uint64)
    for i in range(len(values)):
        h = np.uint64(0x84222325CBF29CE4)
        for k in range(128):
            h = (h ^ values[i, k]) * np.uint64(0x100000001B3)
        out[i] = h
    return out


def project(lex, witness, workers):
    a, x, b, y = witness.T.astype(np.int64)
    raw = np.stack(
        (np.minimum(a, y) * pair.BASE + np.maximum(a, y), np.minimum(b, x) * pair.BASE + np.maximum(b, x)),
        axis=1,
    )
    codes, rev = np.unique(raw, return_inverse=True)
    rev = rev.reshape(-1, 2)
    left = (codes // pair.BASE).astype(np.int32)
    right = (codes % pair.BASE).astype(np.int32)
    identity = np.empty(len(left), np.uint64)
    skeleton = np.empty_like(identity)

    def certify_tile(start):
        sl = slice(start, start + 4096)
        identity[sl], skeleton[sl] = unique_products(lex["key"], lex["length"], left[sl], right[sl])

    before = perf_counter()
    list(workers.map(certify_tile, range(0, len(left), 4096)))
    wrong = (identity == 0) | (skeleton == 0)
    exact = np.isin(identity, lex["physical"], kind="sort")
    overlap = np.isin(skeleton, lex["skeleton"], kind="sort")
    eligible = ~(wrong | exact | overlap)[rev].any(1)
    # The first encounter determines the v1 atom order. Repeated certificates
    # are projected once. A 64-bit collision must not merge different drawings.
    used = np.unique(rev[eligible])
    _, take, inv, counts = np.unique(
        identity[used], return_index=True, return_inverse=True, return_counts=True
    )
    inv = inv.ravel()
    selected = used[take]
    collision = used[counts[inv] > 1]
    if len(collision):
        from scripts.discovery.inverse_writer_absent_issue import certify as exact_codes

        certs = exact_codes(lex["key"], lex["length"], left[collision], right[collision])
        require(len(bits.unique(certs)[0]) == int((counts > 1).sum()), "ambiguous digest")
    product = inv[np.searchsorted(used, rev[eligible])]
    matrix = np.empty((len(selected), bits.WIDTH), np.uint8)
    projected = perf_counter()

    def encode(start):
        sl = slice(start, start + 4096)
        ids = selected[sl]
        matrix[sl] = pack.encode(lex["key"], lex["length"], left[ids], right[ids])

    encode(0)
    first = perf_counter() - projected
    list(workers.map(encode, range(4096, len(selected), 4096)))
    stats = dict(
        raw=len(codes),
        uncertain=int(wrong.sum()),
        exact_fit=int(exact.sum()),
        skeleton_fit=int(overlap.sum()),
        unique=len(matrix),
        eligible=int(eligible.sum()),
        certify_s=projected - before,
        first_projection_s=first,
        projection_s=perf_counter() - projected,
    )
    return np.flatnonzero(eligible), product, matrix, stats


@njit(cache=True)
def commit(pairs, sides, products, valid, n):
    alternatives = np.full((n, pair.CAP), -1, np.int32)
    partner = np.full_like(alternatives, -1)
    counter = np.full_like(alternatives, -1)
    count = np.zeros(n, np.int32)
    orientation = np.zeros(n, np.int32)
    accepted = np.zeros(len(pairs), np.bool_)
    for i in range(len(pairs)):
        if not valid[i]:
            continue
        a, b = pairs[i]
        x, y = products[i]
        if a == b or x == y:
            continue
        repeated = False
        for slot in range(pair.CAP):
            if alternatives[a, slot] == x or alternatives[b, slot] == y or partner[a, slot] == b:
                repeated = True
        if repeated:
            continue
        accepted[i] = True
        for side in range(2):
            u = pairs[i, side]
            pos = count[u]
            if pos >= pair.CAP:
                raise ValueError("degree exceeded")
            alternatives[u, pos] = products[i, side]
            partner[u, pos] = pairs[i, 1 - side]
            counter[u, pos] = products[i, 1 - side]
            orientation[u] |= 1 << sides[i, side]
            count[u] += 1
    return accepted, alternatives, partner, counter, orientation


def finish(lex, owners, witness, orientation, products, matrix):
    reference = np.frombuffer(vocab.column("bits"), np.uint8).reshape(-1, bits.WIDTH)
    require(len(reference) == len(lex["owners"]), "positive order")
    # Treat any match on all 8192 non-torsion bits as unsafe, even when the
    # final channel differs. This includes all exact full-bit collisions.
    p = hashes(reference.view(np.uint64))
    q = hashes(matrix.view(np.uint64))
    duplicate = np.isin(q, p, kind="sort")
    _, equiv, num = np.unique(q, return_inverse=True, return_counts=True)
    unsafe = duplicate | (num[equiv.ravel()] > 1)
    valid = ~unsafe[products].any(1)
    accepted, index, partner, counter, mask = commit(owners, orientation, products, valid, len(reference))
    selected = np.unique(index[index >= 0])
    renumber = np.full(len(matrix) + 1, -1, np.int32)
    renumber[selected] = np.arange(len(selected))
    addresses = renumber[index]
    links = np.column_stack((owners[accepted], renumber[products[accepted]])).astype(np.int32)
    data = dict(
        owners=lex["owners"],
        index=addresses,
        partner=partner,
        counter=renumber[counter],
        pairs=links,
        witness=witness[accepted],
        orientation=orientation[accepted],
    )
    packed = np.ascontiguousarray(matrix[selected])
    stats = dict(
        prefix_fit=int(duplicate.sum()),
        other_prefix=int(unsafe.sum() - duplicate.sum()),
        links=len(links),
        negatives=len(packed),
        eligible=int((mask > 0).sum()),
        degree=np.bincount((index >= 0).sum(1), minlength=pair.CAP + 1).tolist(),
        both=int((mask == 3).sum()),
    )
    orig = reference[:, :256].copy().view(np.uint64)
    negative = packed[:, :256].copy().view(np.uint64)
    left, right = links[:, :2].ravel(), links[:, 2:].ravel()
    a, b = orig[left], negative[right]
    inter = np.bitwise_count(a & b).sum(1)
    sim = inter / np.bitwise_count(a | b).sum(1)
    stats.update(
        morgan=np.quantile(sim, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist(), below_25=int((sim < 0.25).sum())
    )
    return data, packed, stats


def run():
    start = perf_counter()
    lex = pair.load()
    owners, witness, orientation, stats = pair.choose(lex)
    picked = perf_counter()
    print("pair selection", stats, picked - start, flush=True)
    require(len(owners) > 0, "no legal swaps")
    with ThreadPoolExecutor(max_workers=grant()) as workers:
        selected, products, matrix, profile = project(lex, witness, workers)
    print("projected", profile, flush=True)
    out, packed, counts = finish(
        lex, owners[selected], witness[selected], orientation[selected], products, matrix
    )
    path = ROOT / "support.npz"
    with path.open("xb") as f:
        np.savez(f, **out)
    bitfile = ROOT / "bits.u8"
    with bitfile.open("xb") as f:
        f.write(packed)
    return dict(
        schema="casmi.discovery.counterjoin.v1",
        fit=vocab.fit.RECEIPT_SHA,
        teacher=[0],
        owners=vocab.fit.OWNERS_SHA,
        pairs=vocab.fit.PAIRS_SHA,
        vocab=pair.PIN,
        selection=grammar.digest(pair.__file__),
        code=grammar.digest(__file__),
        encoder=grammar.digest(pack.__file__),
        channels=["morgan2-2048", "morgan3-4096", "atompair-2048", "torsion-1024"],
        support=grammar.digest(path),
        bits=grammar.digest(bitfile),
        support_bytes=path.stat().st_size,
        count=counts,
        profile=profile,
        search=stats,
        pick_s=picked - start,
        total_s=perf_counter() - start,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(ROOT / "receipt.json", doc)
    print(doc)
