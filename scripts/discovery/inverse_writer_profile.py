"""Validate reconstruction on fitting molecules and save the first complete projected shard."""

from time import perf_counter

import numpy as np

from casmi import cache, usage
from scripts.discovery import frontier_real_model as source
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery import refit_structure
from scripts.discovery.frontier_real import require

ROWS = 4096


def check_parity():
    labels, fit, _ = grammar.roster()
    pack = refit_structure.load(grammar.protocol.FORMULAS)
    columns = source.store_columns()
    prepared = []
    positions = []
    triangles = []
    edges = []
    rows = labels.rows[fit.idx]
    subset = np.linspace(0, len(rows) - 1, 1024, dtype=np.int64)
    for seq, i in enumerate(subset):
        r = rows[i]
        item = source.read(columns, r)
        if item is None or next(source.forms(*item), None) is None:
            continue
        z, h, q, g = item
        atoms, pairs, features = grammar.graph_arrays(columns, r)
        # Only use connected single-bond cuts with both sides eligible.
        parts = grammar.pieces(atoms, pairs, features)
        truth = source.key(z, g, h, q)
        for (a, fa), (b, fb) in zip(parts, parts[1:], strict=False):
            if not np.array_equal(fa + fb, fit.formulas[i]):
                continue
            lbl, bonds, orders = bits.stitch(a, b)
            code = bits.certificate(lbl & (grammar.RING - 1), *bits.csr_of(len(lbl), bonds, orders))
            if code.astype(np.int32).tobytes() + b"!" != truth:
                continue
            prepared.extend((a, b))
            positions.append(fit.idx[i])
            triangles.append(bool((atoms[:, 6] == 3).any()))
            edges.append(len(pairs))
            break
        if seq % 256 == 255:
            cache.release_random()
    cache.release_random()
    require(len(positions) > 100, "insufficient donor comparison")
    length = np.array(list(map(len, prepared)), np.int32)
    key = np.zeros((len(prepared), int(length.max())), np.int32)
    for i, c in enumerate(prepared):
        key[i, : len(c)] = c
    first = np.arange(0, len(prepared), 2, dtype=np.int32)
    packed = bits.encode(key, length, first, first + 1)
    expected = pack.bits[positions]
    errors = [
        int(np.any(packed[:, lo:hi] != expected[:, lo:hi], axis=1).sum())
        for lo, hi in ((0, 256), (256, 768), (768, 1024), (1024, 1152))
    ]
    invalid = int(np.sum(np.any(packed != expected, axis=1) & ~np.array(triangles)))
    stats = dict(
        teachers=len(first),
        differences=errors,
        triangles=sum(triangles),
        nontriangle_errors=invalid,
        mean_bonds=float(np.mean(edges)),
    )
    print("Parity", stats, flush=True)
    require(not any(errors[:3]) and not invalid, "inverse drawing projection mismatch")
    return stats


def run():
    start = perf_counter()
    lex = bits.load()
    left, right = bits.payload(lex)
    parity = check_parity()
    before = perf_counter()
    a, b = left[:ROWS], right[:ROWS]
    keys = lex["key"], lex["length"]
    codes = bits.certificates(*keys, a, b)
    take, _ = bits.unique(codes)
    mid = perf_counter()
    packed = bits.encode(*keys, a[take], b[take])
    skeleton = bits.certificates(*keys, a[take], b[take], True)
    end = perf_counter()
    out = grammar.ROOT / "profile.npz"
    with out.open("xb") as f:
        np.savez(f, codes=codes, take=take, bits=packed, skeleton=skeleton)
    return dict(
        pieces=bits.PIECES,
        code=grammar.digest(bits.__file__),
        profile=grammar.digest(out),
        raw=ROWS,
        distinct=len(take),
        parity=parity,
        auth_s=before - start,
        certificate_s=mid - before,
        fp_and_skeleton_s=end - mid,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(process=usage.process(), scope=scope.report())
    print(result)
    grammar.stamp(grammar.ROOT / "profile.json", result)
