"""Build a complement-only bridge inventory from the signed physical fit addresses."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi import cache, usage
from casmi.structure.digests import DigestStore
from scripts.discovery import fit_projection as fit
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as bridge
from scripts.discovery import panel_targets_issue
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_counterjoin_20261212")
MAXIMA = np.full(16, 32767, np.int32)  # no panel-dependent limits


def column(name):
    doc = json.loads(fit._read(fit.ROOT / "receipt.json", fit.RECEIPT_SHA))
    require(
        doc["binding"] == fit._binding() and doc["role"] == "fit" and doc["teacher"] == [0],
        "fit role mismatch",
    )
    return fit._read(fit.ROOT / name, doc["files"][name], fit._sizes(doc["binding"])[name])


def addresses():
    pairs = fit.fit_rows()
    owners = np.frombuffer(column("owners"), "<u4")
    require(
        np.array_equal(owners, np.unique(pairs[:, 1]))
        and grammar.sha(owners) == fit.OWNERS_SHA
        and len(owners) == 70902,
        "foreign owner axis",
    )
    names, keys = panel_targets_issue._source(SimpleNamespace(owners=owners, pairs=pairs))
    require(grammar.sha(keys.to_numpy().astype("S14")) == fit._binding()["keys"], "foreign positive keys")
    rows = panel_targets_issue._cached(names, keys)
    require(len(np.unique(rows)) == len(owners), "duplicate graph source")
    return owners, rows


def split(graph):
    """Every eligible cut contributes exactly its two complementary marked halves."""
    n = len(graph[0])
    if n < 6:
        return []
    minimum = max(3, (n + 2) // 3)
    cuts = bridge.halves(*graph, minimum, n - minimum, MAXIMA)
    require(len(cuts) % 2 == 0, "unpaired reciprocal cut")
    return cuts


def build(owners, rows):
    columns = grammar.model.store_columns()
    archive = DigestStore()
    archive.check()
    physical = archive.identity[rows]
    skeleton = archive.skeleton[rows]
    require((physical != 0).all() and (skeleton != 0).all(), "unknown positive digests")
    groups = np.frombuffer(column("groups"), "<i8")
    labels = {}
    formulas = []
    candidates = []
    group_inventory = np.zeros((groups.max() + 1, 16), np.int32)

    def intern(piece):
        key, f = piece
        sig = key.tobytes()
        index = labels.get(sig)
        if index is None:
            index = labels[sig] = len(labels)
            formulas.append(f)
        return index

    for j, i in enumerate(np.argsort(rows)):
        if j % 256 == 255:
            cache.release_random()
        graph = grammar.graph_arrays(columns, rows[i])
        atoms = graph[0]
        info = np.bincount(atoms[:, 0], minlength=16).astype(np.int32)
        info[1] += int(atoms[:, 2].sum())
        f = group_inventory[groups[i]]
        require(not f.any() or np.array_equal(info, f), "inconsistent fit formula")
        f[:] = info
        parts = split(graph)
        seen = set()
        for a, b in zip(parts[::2], parts[1::2], strict=True):
            require(np.array_equal(a[1] + b[1], f), f"bad inventory closure at {i}")
            ids = tuple(sorted((intern(a), intern(b))))
            if ids not in seen:
                candidates.append((int(i), *ids))
                seen.add(ids)
    cache.release_random()
    require(np.array_equal(np.unique(group_inventory, axis=0), group_inventory), "invalid fit formula order")
    width = max(map(len, labels)) // 4
    key = np.zeros((len(labels), width), np.int32)
    length = np.empty(len(labels), np.int32)
    for raw, i in labels.items():
        length[i] = len(raw) // 4
        key[i, : length[i]] = np.frombuffer(raw, "<i4")
    cuts = np.asarray(candidates, np.int32)
    return dict(
        owners=owners,
        key=key,
        length=length,
        inventory=np.stack(formulas),
        cuts=cuts,
        rows=rows,
        physical=physical,
        skeleton=skeleton,
        formula=group_inventory,
    )


def run():
    owners, rows = addresses()
    data = build(owners, rows)
    _, sizes = np.unique(data["inventory"], axis=0, return_counts=True)
    cuts = data["cuts"]
    ROOT.mkdir()
    path = ROOT / "vocab.npz"
    with path.open("xb") as f:
        np.savez(f, **data)
    return dict(
        fit=fit.RECEIPT_SHA,
        owner_sha=grammar.sha(owners),
        rows=grammar.sha(rows),
        source=grammar.digest(__file__),
        projection=grammar.digest(panel_targets_issue.__file__),
        splicer=grammar.digest(bridge.__file__),
        stamp=grammar.digest(path),
        code_width=data["key"].shape[1],
        pieces=len(data["key"]),
        formulas=len(sizes),
        cuts=len(cuts),
        eligible=len(np.unique(cuts[:, 0])),
        quantiles=np.quantile(sizes, [0, 0.5, 0.9, 0.99, 1]).tolist(),
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(ROOT / "vocab.json", doc)
    print(doc)
