"""Post-issue FIT-only source supervision. No development contacts are opened."""

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_fit_unlisted as source
from scripts.discovery import novel_full_sources as offers
from scripts.discovery import round_grade
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = offers.ROOT
PIN = "65d2040f628db9bc67b3ebab7a4481d854f0e5c6f4241d57fd09a5cc0b0cc74c"
EDGES = offers.grid.origin.PIN
N = source.fit.source.N
D = offers.grid.origin.D
LEVELS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def binding():
    return dict(
        roster=PIN,
        edges=EDGES,
        fit=source.binding(),
        nomination=offers.binding("fit"),
        depths=list(LEVELS),
        operator=io.digest(__file__),
        role="fit",
        allow_promotion=False,
        allow_evaluation=False,
    )


def attach(h, source):
    a = source["contacts"]

    def code(owner, sid, shift):
        require(
            (sid >= 0).all() and (sid < 100_000_000).all() and (shift >= 0).all() and (shift < D).all(),
            "unexpected donor",
        )
        return (owner.astype(np.int64) * 100_000_000 + sid) * D + shift

    measured = code(h["owner"], h["sid"], h["shift"])
    potential = code(a[:, 0], a[:, 1], source["shift"])
    queries = np.unique(potential)
    places = np.minimum(np.searchsorted(queries, measured), len(queries) - 1)
    slots = np.flatnonzero(queries[places] == measured)
    seq = slots[np.argsort(measured[slots])]
    values = measured[seq]
    require((np.diff(values) > 0).all(), "duplicate source proposals")
    where = np.minimum(np.searchsorted(values, potential), len(seq) - 1)
    present = values[where] == potential
    witness = np.where(present, seq[where], -1).astype(np.int32)
    labels = np.zeros(len(h["sid"]), bool)
    labels[slots] = True
    require(np.array_equal(np.unique(witness[present]), slots), "missing contact")
    return labels, witness


def evaluate(h, s, y, labels):
    who = s["source"]
    require(
        np.array_equal(who, np.sort(h["who"])) and np.array_equal(y.folds[h["who"]], h["fold"]), "owner drift"
    )
    index = np.full(N, -1, np.int32)
    index[who] = np.arange(len(who))
    right = np.flatnonzero(labels)
    rank = h["rank"][right].astype(np.int32)
    row = index[h["owner"][right]]
    prior = h["eligible"][right]
    require(np.all(row >= 0), "foreign fit row")
    values = np.where(np.column_stack((prior, rank >= 0)), np.tile(rank + 1, (1, 2)), 9999)
    first = np.full((len(who), 4), 9999, np.int32)
    counts = np.zeros_like(first)
    np.minimum.at(first, row, values)
    np.add.at(counts, row, values < 9999)
    require((counts <= s["full"][:, 1, None]).all(), "impossible support")
    out = {}
    controls = (s["public"][:, 0] > 0) | s["h"]
    for name, m in dict(
        unindexed=~y.indexed[who], omitted=y.indexed[who], matched=np.isin(who, s["matched"][:, 0])
    ).items():
        flags = first[m, None, :] <= np.array(LEVELS)[None, :, None]
        contrast = flags.astype(float)
        _, interval = round_grade.intervals(
            y.family[who[m]], contrast[:, :, 1, None] - contrast[:, :, 0, None], draws=4096
        )
        reached = flags[:, -1]
        out[name] = dict(
            n=int(m.sum()),
            prior=int(controls[m].sum()),
            possible=int((s["full"][m, 0] > 0).sum()),
            depths=flags.sum(0).tolist(),
            family95=interval[:, 0, :].tolist(),
            rr=(np.where(reached, 1 / first[m], 0)).mean(0).tolist(),
            support={str(k): (counts[m] >= k).sum(0).tolist() for k in (1, 2, 3, 4, 8, 16)},
            beyond=(reached & ~controls[m, None]).sum(0).tolist(),
            combined=(reached | controls[m, None]).sum(0).tolist(),
            both=int((reached[:, 0] & reached[:, 1]).sum()),
        )
    return out


def run():
    _, h = offers.load(PIN)
    _, s = source.load(EDGES)
    y = source.fit.fit_routes_target.load(source.fit.ranks.TARGET)
    labels, witness = attach(h, s)
    stats = evaluate(h, s, y, labels)
    path = ROOT / "supervision.npz"
    with path.open("xb") as f:
        np.savez(f, labels=labels, witness=witness)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        rows=int(labels.sum()),
        witnesses=int((witness >= 0).sum()),
        stats=stats,
    )


def load(pin):
    doc = read_receipt(ROOT / "supervision.json", pin)
    require(doc["binding"] == binding(), "different supervised fit sources")
    with np.load(checked(ROOT / "supervision.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    print("contacts", result["rows"], result["witnesses"], result["scope"], result["process"])
    for name, report in result["stats"].items():
        print(name, {k: v for k, v in report.items() if k != "family95"}, report["family95"][-1])
    io.stamp(ROOT / "supervision.json", result)
