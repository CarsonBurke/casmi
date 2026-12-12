"""Role-limited checks of the complementary witnesses and the v1 atom-order caveat."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import counterjoin as support
from scripts.discovery import counterjoin_pairs as pair
from scripts.discovery import counterjoin_vocab as vocab
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery.frontier_real import require


def encode(u, a, b, n):
    return (u.astype(np.int64) * n + a) * n + b


def intersections(truth, alternatives, owner, address):
    counts = np.zeros(4, np.int64)
    for start in range(0, len(owner), 4096):
        sl = slice(start, start + 4096)
        a = truth[owner[sl]]
        b = alternatives[address[sl]]
        for j, (lo, hi) in enumerate(((0, 256), (256, 768), (768, 1024), (1024, 1152))):
            counts[j] += np.sum((a[:, lo:hi] == b[:, lo:hi]).all(1))
    return counts.tolist()


def run():
    s = support.load()
    v = pair.load()
    doc = json.loads((support.ROOT / "receipt.json").read_bytes())
    path = support.ROOT / "support.npz"
    require(grammar.digest(path) == doc["support"], "changed pair evidence")
    with np.load(path, allow_pickle=False) as archive:
        witness = archive["witness"]
    first, last = s.pairs[:, :2].T
    a, x, b, y = witness.T
    n = len(v["key"])
    cuts = encode(*v["cuts"].T, n)
    u = np.r_[first, last]
    left, right = np.r_[a, b], np.r_[x, y]
    oriented = encode(u, left, right, n)
    actual = encode(u, np.minimum(left, right), np.maximum(left, right), n)
    reverse = encode(u, right, left, n)
    require(np.isin(actual, cuts, kind="sort").all(), "foreign cut")
    require(np.array_equal(v["inventory"][x], v["inventory"][y]), "formula swap")
    charge, root, shell, _ = pair.features(v["key"], v["length"])
    require(np.array_equal(charge[x], charge[y]), "root or charge drift")
    require((x != y).all() and (a != b).all() and (first != last).all(), "trivial swap")
    oriented_both = (left != right) & np.isin(reverse, oriented, kind="sort")
    count = len(np.unique(u[oriented_both]))
    truth = np.frombuffer(vocab.column("bits"), np.uint8).reshape(-1, 1152)
    channels = intersections(truth, s.bits, u, np.r_[s.pairs[:, 2], s.pairs[:, 3]])
    _, starts = np.unique(u, return_index=True)
    subset = starts[np.linspace(0, len(starts) - 1, 2048, dtype=np.int32)]
    lhs, rhs = np.minimum(left[subset], right[subset]), np.maximum(left[subset], right[subset])
    reassembled = pack.encode(v["key"], v["length"], lhs, rhs)
    source = truth[u[subset]]
    diff = source != reassembled
    changed = [int(diff[:, a:b].any(1).sum()) for a, b in ((0, 256), (256, 768), (768, 1024), (1024, 1152))]
    columns = grammar.model.store_columns()
    ring = []
    for row in v["rows"][u[subset]]:
        atoms = grammar.graph_arrays(columns, row)[0]
        ring.append(bool((atoms[:, 6] == 3).any()))
    return dict(
        signed=s.sha256,
        code=grammar.digest(__file__),
        count=len(u),
        same_cut_both=count,
        same_root=int((root[x] == root[y]).sum()),
        same_shell=int((shell[x] == shell[y]).sum()),
        equality=channels,
        rejoined=len(subset),
        triangles=sum(ring),
        different=changed,
        no_triangle=int((diff.any(1) & ~np.array(ring)).sum()),
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(support.ROOT / "audit.json", doc)
    print(doc)
