"""Issue all legal TRAIN drawings. The receiver only supplies its formula."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery.frontier_real import require

PROFILE = "f6bf617cb4a7a8859acbb3dec9e2947088758f3781a87200b0afa35841444cf5"


def release():
    root = grammar.ROOT
    lex = bits.load()
    labels, _, receivers = grammar.roster()
    owners = labels.owners[receivers.idx]
    require(np.array_equal(receivers.formulas, lex["formulas"][lex["group"]]), "changed allowed inventory")
    raw = (root / "profile.json").read_bytes()
    require(grammar.sha(raw) == PROFILE, "unknown initial shard")
    profile = json.loads(raw)
    require(
        profile["code"] == grammar.digest(bits.__file__)
        and profile["pieces"] == bits.PIECES
        and profile["profile"] == grammar.digest(root / "profile.npz"),
        "changed initial shard",
    )
    with np.load(root / "profile.npz", allow_pickle=False) as f:
        shard = dict(f)
    return lex, owners, shard


def tile(start, stop):
    for x in range(start, stop, 4096):
        yield slice(x, min(x + 4096, stop))


def generate(pool):
    lex, owners, shard = release()
    left, right = bits.payload(lex)
    keys = lex["key"], lex["length"]
    size = len(shard["codes"])
    exact = np.zeros((len(left), 44), np.int32)
    exact[:size] = shard["codes"]
    start = perf_counter()

    def identify(sl):
        exact[sl] = bits.certificates(*keys, left[sl], right[sl])

    list(pool.map(identify, tile(size, len(left))))
    raw_group = np.repeat(np.arange(len(lex["counts"])), lex["counts"])
    take, rev = bits.unique(exact)
    by_formula = raw_group[take]
    require(np.array_equal(by_formula[rev], raw_group), "one graph from distinct inventories")
    prior = np.bincount(rev, weights=lex["freq"][left] * lex["freq"][right])
    order = np.argsort(by_formula, kind="stable")
    off = np.r_[0, np.bincount(by_formula, minlength=len(lex["counts"])).cumsum()]
    take = take[order]
    p, q = left[take], right[take]
    projected = perf_counter()
    path = grammar.ROOT / "bits.u8"
    require(not path.exists() and not path.is_symlink(), "refusing to overwrite graph features")
    packed = np.memmap(path, mode="w+", dtype=np.uint8, shape=(len(take), bits.WIDTH))
    skeleton = np.empty((len(take), 44), np.int32)
    previous = take < size
    old = np.full(size, -1, np.int64)
    old[shard["take"]] = np.arange(len(shard["take"]))
    reuse = old[take[previous]]
    require(np.min(reuse) >= 0 and len(reuse) == len(shard["take"]), "invalid first representative")
    packed[previous] = shard["bits"][reuse]
    skeleton[previous] = shard["skeleton"][reuse]
    ids = np.flatnonzero(~previous)

    def feature(sl):
        j = ids[sl]
        packed[j] = bits.encode(*keys, p[j], q[j])
        skeleton[j] = bits.certificates(*keys, p[j], q[j], True)

    list(pool.map(feature, tile(0, len(ids))))
    packed.flush()
    end = perf_counter()
    ranks = grammar.ROOT / "released.npz"
    with ranks.open("xb") as f:
        np.savez(
            f,
            owners=owners,
            group=lex["group"],
            formula=lex["formulas"],
            off=off,
            exact=exact[take],
            skeleton=skeleton,
            popularity=prior[order],
            first=p,
            last=q,
        )
    return dict(
        issuer=grammar.digest(__file__),
        profile=PROFILE,
        bits=grammar.digest(path),
        released=grammar.digest(ranks),
        raw=len(left),
        unique=len(take),
        comparisons=int(np.diff(off)[lex["group"]].sum()),
        zero=int(np.sum(np.diff(off)[lex["group"]] == 0)),
        first_shard=len(reuse),
        certificate_s=projected - start,
        projection_s=end - projected,
        allow_promotion=False,
        oracle_inventory=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=grant()) as pool:
        result = generate(pool)
    result.update(scope=scope.report(), process=usage.process())
    print(result)
    grammar.stamp(grammar.ROOT / "release.json", result)
