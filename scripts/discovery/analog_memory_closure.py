"""Bind cross-route alias checks to the existing K2 acquisitions and precursor census."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.eval.transfer import checked
from casmi.inverse import analog_memory_closure as law
from scripts.discovery import analog_memory_quartets as wide
from scripts.discovery import inverse_writer as io
from scripts.discovery import rel_completion_raw_shift_order as old
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_analog_raw_20261212/closure")
EARLIER = "9125f4bb7e217918ad26e2e773569a9d32dbb20c9961cac0b24b012e9c5aa01e"
QUARTETS = "c51906cd9120eb481709e017ba492edd3364daeedbeef2cce93936fa7acb148d"
ROLES = wide.order.ROLES
k1, k2 = old.projection.k1, old.projection.k2


def binding():
    return dict(
        earliest=old.PRIOR,
        earlier=EARLIER,
        edits=wide.ORDER,
        quartets=QUARTETS,
        release=wide.binding(),
        earlier_policy=old.binding(),
        operator=io.digest(__file__),
        law=io.digest(law.__file__),
        metric=io.digest(chem.__file__),
        promotion=False,
    )


def metadata(reader, pin, role):
    d = read_receipt(reader.ROOT / "inputs.json", pin)
    require(d["binding"] == reader.binding(), "changed K2 acquisition")
    info = d["reports"][role]
    with np.load(checked(reader.ROOT / (role + ".npz"), info["sha"]), allow_pickle=False) as f:
        rows = {k: f[k] for k in ("sid", "index", "slots", "owners", "names")}
    require(
        io.sha(rows["owners"]) == info["owners"]
        and io.sha(rows["slots"]) == info["slots"]
        and np.array_equal(rows["slots"] >= 0, rows["index"] > 0)
        and len(rows["names"]) + 1 == len(rows["sid"]),
        "unmatched physical addresses",
    )
    return rows


def joined(role, lower, upper, sources, skeleton):
    panels = [metadata(reader, pin, role) for reader, pin in sources]
    support = [lower["old"], lower["h"], upper["slots"]]
    require(
        all(
            np.array_equal(t["slots"], v) and np.array_equal(t["owners"], upper["owners"])
            for t, v in zip(panels, support, strict=True)
        )
        and np.array_equal(lower["sid"], upper["sid"])
        and np.array_equal(lower["db"], upper["db"]),
        "head or owner mismatch",
    )
    offsets = np.cumsum([0] + [len(t["names"]) for t in panels])
    classes = law.prefix(lower["alias"], upper["alias"], offsets[2] + 1)
    universe = np.concatenate(
        [np.array([0], np.uint64), *[s[t["sid"][1:]] for t, s in zip(panels, skeleton, strict=True)]]
    )
    # The physical offset is applied only after the row-zero sentinel.
    originals = np.column_stack(
        [
            np.where(t["index"] > 0, t["index"] + start, 0)
            for t, start in zip(panels, offsets[:-1], strict=True)
        ]
    )
    valid = classes > 0
    require(
        np.array_equal(universe[originals[valid]], universe[classes[valid]]),
        "alias class spans incompatible skeletons",
    )
    position = law.overlaps(classes, universe, 256)
    ids, back = np.unique(classes.ravel()[position], return_inverse=True)
    words = []
    for i, table in enumerate(panels):
        index = ids[(ids > offsets[i]) & (ids <= offsets[i + 1])] - 1 - offsets[i]
        words.extend(table["names"][index])
    texts, inverse = np.unique(np.asarray(words, dtype="S"), return_inverse=True)
    codes = inverse.ravel()[back.ravel()].astype(np.int32)
    query = pl.Series("smiles", [s.decode() for s in texts], dtype=pl.String)
    hits = chem.MetricKeys().held(query)
    require(len(ids) == len(words) and len(codes) == len(position), "misplaced SMILES")
    return dict(classes=classes, position=position, codes=codes, words=texts), dict(
        owners=io.sha(upper["owners"]),
        alias=[io.sha(lower["alias"]), io.sha(upper["alias"])],
        measured=np.array([int((p >= 0).sum()) for p in support]).tolist(),
        positions=len(position),
        cross_owners=len(np.unique(position // 384)),
        names=len(texts),
        cached=hits.height,
        cold=len(texts) - hits.height,
    )


def issue():
    start = perf_counter()
    _, upper = wide.order.load(wide.ORDER)
    lower = old.load(EARLIER)
    earlier = old.base.old.prior
    previous = earlier.ids.load(earlier.SKELETON)
    exchange = old.inventory.load(old.SKELETON)
    ranking = wide.ranking
    report = read_receipt(ranking.ROOT / "rank.json", wide.order.projection.PIN)
    require(report["binding"] == ranking.binding(), "different rank authority")
    with np.load(checked(ranking.ROOT / "rank.npz", report["sha"]), allow_pickle=False) as f:
        product = f["skeleton"]
    sources = [
        (k1, k2.K1),
        (old.projection, read_receipt(old.ROOT / "effects.json", old.PRICES)["binding"]["projection"]),
        (
            wide.order.projection,
            read_receipt(wide.order.ROOT / "effects.json", wide.order.PIN)["binding"]["projection"],
        ),
    ]
    ready = perf_counter()
    report = {}
    record = {}
    for role, x, y in zip(ROLES, wide.panels(lower), wide.panels(upper), strict=True):
        entries, report[role] = joined(role, x, y, sources, (previous, exchange, product))
        record.update({role + "_" + k: v for k, v in entries.items()})
    path = ROOT / "overlap.npz"
    with path.open("xb") as f:
        np.savez(f, **record)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        reports=report,
        load_s=ready - start,
        plan_s=perf_counter() - ready,
    )


def load(pin):
    doc = read_receipt(ROOT / "overlap.json", pin)
    require(doc["binding"] == binding(), "changed active alias policy")
    with np.load(checked(ROOT / "overlap.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "overlap.json", doc)
