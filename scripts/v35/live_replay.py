"""Replay every Direct development slate from frozen FoldA evidence.

Two layouts share the same measured grid, cached physical basis and neural
weights. No Forward model is loaded. The published outputs are opened only
after both layouts have issued their own scores.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.molstore import MolStore, mol_cache
from casmi.v34 import physical_grid, receipt, serving
from casmi.v35 import grid, ranking
from casmi.v35.choice import ARMS
from scripts.discovery import system_incumbent
from scripts.v33 import issue_physical
from scripts.v34 import slate_model, slate_model_domains
from scripts.v34 import slate_model_issue as physical
from scripts.v34 import slate_physics as tape
from scripts.v34.slate_physics import require
from scripts.v35 import issue, lineage, live_model, live_reader, provenance, slates, train

REPORT = Path("data/tmp/v35_live_replay_20261211/report.json")
PINS = {
    live_reader: "a82fabc39d99655ab047037243563b5ca2d364b1f54f0f4abd2e6abc691ce5c4",
    live_model: "fa0ab412e0c170b09cb39b123031737c8ec8a8801de5c0a5354144162b71ea82",
    grid: "5608f4b22e6e3c8b9272f9c611544d07b497fcd25f7f78e214aa30b4c025974b",
    ranking: "44eca0531558230e17580c454667dc52fce1c9256b1a13d04350fcfb4a7ca838",
    serving: "b949a61c998f2d989c06c74231804f302010ad07d6c5037bd78892eaff46a77a",
    physical_grid: "3bce61c2d94917aff37328fdae785dc4a605e1ff0960d414388e3c59c5fbedd5",
    system_incumbent: "6c7711bf34deef1c9b35de0ecdbcdb638370b3e79eb89549af399cf72969b79c",
    lineage: "2b878ef1cdf30e001dc2eafd9acdf92eff8bcb4e5268b54939f499c6296a81be",
    provenance: "0bed6f5f077bc12b91664f45fb9dad832da0ef14a15a11d222700e8e2ccbde0a",
    slates: "5c8c192a5ccd815bda77f09b68b8bb43eb6584667bbea2006ba6619172fd681b",
    issue: "7b2159344ecbd4a5e8b7da24af4ffa9fca171d9373366835a1c3d23a64d3ed60",
}


def _sources(expected):
    require(train.sha(__file__) == expected, "replay source drift")
    for module, digest in PINS.items():
        require(train.sha(module.__file__) == digest, f"source drift in {module.__name__}")
    return {module.__name__: digest for module, digest in PINS.items()}


def _weights():
    fit = tape.receipt(slates.FIT, lineage.FIT)
    training = tape.receipt(provenance.ROOT / "fit", lineage.GRID)
    measured = tape.receipt(slates.domains.ROOT, lineage.PHYSICS)
    require(
        fit["schema"] == "casmi.v35.fit.v1"
        and fit["role"] == training["role"] == "fit"
        and fit["allow_promotion"] is training["allow_promotion"] is False
        and fit["uniform"] is True
        and fit["grid_sha"] == provenance.FIT == lineage.GRID
        and fit["trainer"] == train.sha(train.__file__)
        and fit["inputs"] == train.sha(Path(__file__).with_name("choices.py"))
        and fit["sources"] == train.sources()
        and fit["epochs"] == train.EPOCHS == 10
        and tuple(fit["arms"]) == ARMS
        and fit["weights"] == lineage.WEIGHTS
        and training["schema"] == provenance.SCHEMA
        and training["parent"] == provenance.HISTORICAL["fit"]
        and training["obs_channels"] == measured["obs_channels"] == list(tape.OBS)
        and training["global_channels"] == measured["global_channels"] == list(tape.GLOBAL)
        and training["forward"] == measured["forward"] == receipt.FORWARD
        and training["training"] == measured["training"] == receipt.FIT_PHYSICS
        and training["graph_first"] is measured["graph_first"] is True
        and all(
            training["sources"][key] == measured["sources"][key]
            for key in ("kernel", "extractor", "load", "export", "merge")
        ),
        "V35 fit or measured source mismatch",
    )
    return receipt.authenticated(slates.FIT / "weights.pt", lineage.WEIGHTS)


def _array(root, meta, name):
    filename = f"{name}.npy"
    path = slates.grid.checked(root / filename, meta["files"][filename])
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _nodes(slots):
    meta = tape.receipt(slate_model_domains.OUTPUT, lineage.MODEL)
    require(
        meta["calibration"] == receipt.PACKAGE
        and meta["code"] == train.sha(slate_model_domains.__file__)
        and meta["slots"] == slots
        and meta["projection"] == slates.PROJECTION
        and meta["physics"] == lineage.PHYSICS
        and tuple(meta["arms"]) == serving.SCORES,
        "wrong physical control",
    )
    for module in (issue_physical, slates.grid, slate_model, tape, physical, slates.domains):
        require(
            train.sha(module.__file__) == meta["sources"][Path(module.__file__).name], "changed V34 reader"
        )
    issuer = issue_physical.PhysicalIssuer.load(physical.CALIBRATION)
    raw, basis = (_array(slate_model_domains.OUTPUT, meta, k) for k in ("forward", "basis"))
    require(
        raw.shape == (slates.INSTANCES,)
        and basis.shape == (len(raw), len(issuer.names))
        and raw.dtype == basis.dtype == np.float64,
        "invalid physical basis",
    )
    return issuer, raw, basis


def _runs(off, positions):
    """Gather every requested CSR run, including zero-length runs."""
    lengths = off[positions + 1] - off[positions]
    return np.r_[0, lengths.cumsum()], tape._ions(off, positions, lengths)


class Archive:
    """Read-only replacement for Forward and physical basis generation only."""

    _check_grid = staticmethod(slate_model._check_grid)
    readout = staticmethod(slate_model.readout)
    aggregate = staticmethod(slate_model.aggregate)

    def __init__(self, data, rows, nodes):
        self.data, self.rows = data, rows
        self.issuer, self.raw, self.basis_values = nodes
        self.ids = np.repeat(np.arange(len(data["start"]) - 1), np.diff(data["start"]))
        self.stride = int(rows.max()) + 1
        require(self.stride * len(data["start"]) < 2**63 and np.all(rows >= 0), "invalid drawing range")
        self.keys = self.ids * self.stride + rows
        require(np.all(np.diff(self.keys) > 0), "source pairs must be unique and scan-major")
        self.seen = np.zeros(len(rows), dtype=bool)
        self.blocks = []

    def _positions(self, ids, rows):
        require(
            np.all((ids >= 0) & (ids < len(self.data["start"]) - 1))
            and np.all((rows >= 0) & (rows < self.stride)),
            "foreign scan or row",
        )
        key = ids * self.stride + rows
        pos = self.keys.searchsorted(key)
        require(np.all(pos < len(self.keys)) and np.array_equal(self.keys[pos], key), "missing evidence")
        return pos

    def basis(self, issuer, ids, rows, off, obs, scores):
        pos = self._positions(ids, rows)
        return self.raw[pos], self.basis_values[pos]

    def potentials(self, issuer, *args):
        return self.readout(issuer, *self.basis(issuer, *args))

    def forward(self, model, store, spectra, ids, rows, device, **options):
        require(
            options == dict(graph_first=True, fragments=131071, instances=511),
            "unexpected live Forward contract",
        )
        idx = np.unique(self._positions(ids, rows))
        start = self.data["start"]
        _, complete = _runs(start, np.unique(ids))
        require(np.array_equal(idx, complete) and not self.seen[idx].any(), "split or repeated scan")
        self.seen[idx] = True
        take = idx[np.lexsort((self.ids[idx], self.rows[idx]))]
        off, peaks = _runs(self.data["ion_off"], take)
        self.blocks.append([len(take), len(peaks)])
        return physical_grid.PhysicalGrid(
            self.ids[take],
            self.rows[take],
            off,
            torch.from_numpy(self.data["obs"][peaks]),
            torch.from_numpy(self.data["global"][take]),
        )

    def context(self, device):
        return SimpleNamespace(
            device=device, model=None, issuer=self.issuer, _score_unique=self.forward, _projection=self
        )


def _roster(data):
    root = slates.grid.ROOT
    meta = tape.receipt(root, slates.PROJECTION)
    reads = ("start", "owner", "mol_rows", "scan_owner", "scan_ids", "rows")
    start, owner, mol_rows, scan_owner, ids, rows = (_array(root, meta, k) for k in reads)
    direct = system_incumbent.load()
    for k, digest in (
        ("mk", "52f1019ce9b62746f1db3dd6a7f6681106e5246999039d0ef44294c173df1045"),
        ("direct", "83230991631d71b0cdb182879ad6a608d83dfd19e0f3f424318d0fa2546be3a2"),
    ):
        require(hashlib.sha256(direct[k].tobytes()).hexdigest() == digest, f"changed incumbent {k}")
    off, order, slots = slates.assignment()
    adjacent = np.diff(ids[order])
    adjacent[off[1:-1] - 1] = 1
    require(
        np.array_equal(start, direct["start"])
        and len(start) == 845
        and slots == meta["slots"] == "1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c"
        and np.array_equal(np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(owner)])), owner)
        and np.array_equal(ids, np.repeat(np.arange(slates.SCANS), np.diff(data["start"])))
        and len(scan_owner) == slates.SCANS
        and (adjacent > 0).all()
        and np.count_nonzero(np.diff(data["ion_off"][data["start"]]) == 0) == 18
        and np.array_equal(scan_owner[ids[order]], np.repeat(owner, np.diff(off)))
        and np.array_equal(rows[order], np.repeat(mol_rows, np.diff(off))),
        "slot, drawing or acquisition drift",
    )
    groups = np.split(np.argsort(scan_owner, kind="stable"), np.bincount(scan_owner).cumsum()[:-1])
    require(len(groups) == len(start) and all(map(len, groups)), "missing scan owner")
    cache = mol_cache()
    require(cache.root.name == meta["store"], "wrong graph store")
    store = MolStore(cache)
    require(np.count_nonzero(store.status[mol_rows] == 1) == meta["coverage"]["heavy"], "store status drift")
    args = store, SimpleNamespace(kept=range(slates.SCANS)), groups, owner, mol_rows
    return args, direct, off, order, slots, rows


def _published(start):
    neural, original = lineage._published()
    require(np.array_equal(original, start), "changed reference owners")
    root = slate_model_domains.OUTPUT
    meta = tape.receipt(root, lineage.MODEL)
    blob = receipt.authenticated(root / "scores.npz", meta["predictions"])
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        require(tuple(z.files) == serving.SCORES, "wrong physical roster")
        return {**dict(z), **neural}


def compare(reference, actual, start, keys, direct, live_rank=None):
    """Check weak order before exchange and exact literal top-25 order after it."""
    owner = np.repeat(np.arange(len(start) - 1), np.diff(start))
    n = len(owner)
    kept = np.arange(n) - start[owner] < 25
    top_start = np.r_[0, np.minimum(25, np.diff(start)).cumsum()]
    prepared = ranking.validate(start, keys, direct)
    valid = np.ones(n, dtype=bool)
    report = {}
    for arm, x in reference.items():
        y = actual[arm]
        diag = lineage.compare(x, y, start)
        # Every Direct slot here is supported. Independent oracle breaks ties
        # by the supplied Direct score and then key within each owner.
        target = np.lexsort((keys, -direct, -x, owner))[kept]
        ranked = live_rank if live_rank is not None and arm == "full" else prepared.apply(y, valid)
        require(
            ranked.start.dtype == ranked.order.dtype == np.int64
            and ranked.order.shape == target.shape
            and np.array_equal(ranked.start, top_start),
            "wrong issued position axes",
        )
        changed = np.flatnonzero(ranked.order != target)
        groups = np.searchsorted(top_start, changed, side="right") - 1
        diag.update(
            bit_differences=int(np.count_nonzero(x.view(np.uint64) != y.view(np.uint64))),
            top25_positions=len(changed),
            top25_owners=len(np.unique(groups)),
            first_differing_rank=int((changed - top_start[groups]).min()) + 1 if len(changed) else None,
        )
        report[arm] = diag
    return report


def run(device):
    data = slates.transfer()
    args, direct, off, order, slots, rows = _roster(data)
    archive = Archive(data, rows, _nodes(slots))
    reader = live_reader.LiveReader(archive.context(device), _weights(), lineage.WEIGHTS)
    ticks = [perf_counter()]
    nodes = slate_model.readout(archive.issuer, archive.raw, archive.basis_values)
    control = {k: slate_model.aggregate(x, off, order) for k, x in nodes.items()}
    control.update(slates.means(issue.score(reader.models, data, device), off, order))
    ticks.append(perf_counter())
    keys, incumbent = direct["mk"], direct["direct"]
    result = reader.score_packed(*args, keys=keys, direct=incumbent)
    require(
        archive.seen.all()
        and result.ranking is not None
        and np.array_equal(result.scores["n_scans"], np.diff(off)),
        "incomplete live projection",
    )
    ticks.append(perf_counter())
    start = np.r_[direct["start"], slates.SLOTS]
    reference = _published(start)
    checks = {
        "global": compare(reference, control, start, keys, incumbent),
        "live": compare(reference, result.scores, start, keys, incumbent, result.ranking),
    }
    passed = all(
        d["max_abs"] <= lineage.TOL and not d["changed_groups"] and not d["top25_positions"]
        for menu in checks.values()
        for d in menu.values()
    )
    return dict(
        passed=passed,
        checks=checks,
        blocks=archive.blocks,
        slots=slots,
        zero_ion_scans=int(np.count_nonzero(np.diff(data["ion_off"][data["start"]]) == 0)),
        global_s=ticks[1] - ticks[0],
        live_s=ticks[2] - ticks[1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    require(not REPORT.exists(), "existing replay")
    sources = _sources(args.source_sha256)
    start = perf_counter()
    with usage.Scope() as scope:
        report = run("cuda")
    require(sources == _sources(args.source_sha256), "source changed during replay")
    report.update(
        schema="casmi.v35.cached-replay.v1",
        allow_promotion=False,
        source=args.source_sha256,
        sources=sources,
        fit=lineage.FIT,
        weights=lineage.WEIGHTS,
        issue=lineage.ISSUE,
        prior=system_incumbent.PRIOR,
        projection=slates.PROJECTION,
        physics=lineage.PHYSICS,
        model=lineage.MODEL,
        seconds=perf_counter() - start,
        scope=scope.report(),
        process=usage.process(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    REPORT.parent.mkdir(exist_ok=True)
    with REPORT.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(train.sha(REPORT), report)


if __name__ == "__main__":
    main()
