"""Verify original offers against the declared composition and new literal graphs against the cache."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.structure import graph
from casmi.structure.featurise import _rows
from scripts.discovery import atom_context_build as pack
from scripts.discovery import atom_deployment_graphs as extra
from scripts.discovery import atom_menu_deployment as inputs
from scripts.discovery.refit_model_data import digest, require, sha


def verify(menu, y, truth):
    source = inputs.orders.source
    root = inputs.projection.ROOT
    manifest = inputs.read_receipt(root / "receipt.json", inputs.INPUTS)
    grid = source.observed_search.catalogue()
    group = source.lookup(truth.formula, grid)
    require(sha(group) == manifest["files"]["group"], "wrong composition assignment")
    sid = menu.sid[:, :128]
    for start in range(0, len(sid), 2048):
        s = slice(start, start + 2048)
        g = group[s, None]
        live = sid[s] >= 0
        lo = grid.off[g.clip(min=0)]
        hi = lo + grid.reps[g.clip(min=0)]
        require(
            ((~live) | ((g >= 0) & (sid[s] >= lo) & (sid[s] < hi))).all()
            and not np.isin(sid[s], source.branch.ALIASES[:, 1]).any(),
            "foreign composition or noncanonical alias",
        )
    where = group[y.indexed]
    require(
        (
            (where >= 0)
            & (truth.sid[y.indexed] >= grid.off[where])
            & (truth.sid[y.indexed] < grid.off[where] + grid.reps[where])
        ).all(),
        "wrong canonical group",
    )
    ids = np.flatnonzero(~y.indexed)
    names = pl.Series("smiles", truth.smiles[ids].astype(str))
    cache = graph.graph_cache()
    expected = inputs.read_receipt(inputs.targets.deployment_answers.ROOT / "receipt.json", inputs.TARGETS)
    require(cache.root.name == expected["graph"], "different drawn cache")
    rows = _rows(names, cache.found(names))
    require(np.array_equal(rows, truth.graph[ids]), "shifted literal identity")
    return np.sort(rows)


def profile():
    original, labels, truth = inputs.sources()
    menu, y = inputs.append(original, labels, truth)
    print("assignments", menu.identity(), y.forced.sum(), y.has_rival.sum(), flush=True)
    rows = verify(menu, y, truth)
    print("literal", len(rows), np.count_nonzero(rows < pack.native.PHYSICAL), flush=True)
    block = pack.drawings.gather(graph.graph_cache().columns(), rows)
    sizes = np.diff(block["atom_off"])
    print("status", np.bincount(block["status"]), "range", sizes.min(), sizes.max(), flush=True)
    a, b, i, s = pack.encode(*(block[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat")))
    print("packed", len(a), len(b), i, s, flush=True)
    for select in (np.ones(len(y.target), bool), y.n_free):
        print(
            "total, forced, absent, paired",
            select.sum(),
            (select & y.forced).sum(),
            (select & ~y.indexed).sum(),
            (select & y.has_rival).sum(),
            flush=True,
        )


def dictionary(fit, sid):
    """Map the entire second table to existing IDs first and append distinct missing IDs."""
    unique, inverse = np.unique(sid, return_inverse=True)
    require(unique[0] == -1 and np.all(np.diff(fit) > 0) and fit[0] >= 0, "invalid physical support")
    position = np.searchsorted(fit, unique)
    present = fit[np.minimum(position, len(fit) - 1)] == unique
    missing = ~present & (unique >= 0)
    tail = unique[missing]
    address = position.astype(np.int32) + 1
    address[0] = 0
    address[missing] = len(fit) + 1 + np.arange(len(tail), dtype=np.int32)
    index = address[inverse].reshape(sid.shape)
    require(np.array_equal(np.r_[np.int32(-1), fit, tail][index], sid), "changed physical address")
    return tail, index


def fit_rows():
    from scripts.discovery import route_training

    doc = extra.base()
    sid = route_training.extras(extra.fit_inputs.MENU, ("sid",))["sid"]
    rows = np.unique(sid[sid >= 0])
    require(
        sha(rows) == doc["unique"]
        and len(rows) + 2 == doc["counts"]["atom_off"]
        and sha(sid) == doc["menu"]["sid"]
        and doc["source"] == pack.graph.GRAPH,
        "unmatched FIT rows",
    )
    return rows


class Tail(pack.Output):
    """Append only new graph words in the same packed format without a second padding graph."""

    def __init__(self, pool, root, n):
        self.root = root
        self.payload = {
            k: (pool.enter_context((root / k).open("xb")), hashlib.sha256()) for k in extra.FIELDS
        }
        self.counts = dict.fromkeys(extra.FIELDS, 0)
        self.isolated = self.split = self.cursor = 0
        self.sizes = np.zeros(n + 1, np.uint8)

    def close(self):
        require(self.cursor == len(self.sizes) - 1 and self.sizes[1:].all(), "missing extension")
        for key, (f, _) in self.payload.items():
            f.close()
            (self.root / key).chmod(0o400)
        return dict(
            counts=self.counts,
            files={k: h.hexdigest() for k, (_, h) in self.payload.items()},
            isolated=self.isolated,
            disconnected=self.split,
            sizes=np.bincount(self.sizes[1:]).tolist(),
        )


def build(scope):
    root = inputs.ROOT
    require(not root.exists() and root.resolve() == root.absolute(), "occupied graph release")
    original, labels, truth = inputs.sources()
    menu, y = inputs.append(original, labels, truth)
    literal = verify(menu, y, truth)
    fit = fit_rows()
    tail, index = dictionary(fit, menu.sid)
    split = np.searchsorted(tail, pack.native.PHYSICAL)
    require(np.array_equal(tail[split:], literal), "unmatched drawn tail")
    print("new", len(tail), "reused positions", int(((index > 0) & (index <= len(fit))).sum()), flush=True)
    with TemporaryDirectory(dir=root.parent) as tmp, ExitStack() as pool:
        stage = Path(tmp)
        out = Tail(pool, stage, len(tail))
        out.write("index", index.ravel())
        for _, block in pack.native.ordered(
            pack.graph.mount.CATALOGUE / "graph", tail[:split], pack.graph.GRAPH
        ):
            out.append(block)
        out.append(pack.drawings.gather(graph.graph_cache().columns(), literal))
        doc = out.close()
        doc.update(
            binding=extra.binding(),
            menu=menu.identity(),
            builder=digest(__file__),
            encoder=digest(pack.__file__),
            catalogue=pack.graph.GRAPH,
            tail=sha(tail),
            positions=int(menu.valid.sum()),
            reused=int(((index > 0) & (index <= len(fit))).sum()),
            literal=len(literal),
            process=usage.process(),
            scope=scope.report(),
        )
        path = stage / "receipt.json"
        path.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
        path.chmod(0o400)
        pin = digest(path)
        stage.rename(root)
    print("published", pin, doc["counts"], "max", len(doc["sizes"]) - 1, doc["disconnected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("profile", "build"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.step == "profile":
            profile()
        else:
            build(scope)
    print(usage.process(), scope.report())
