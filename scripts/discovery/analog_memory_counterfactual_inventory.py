"""One physical parent-axis projection for all direct and shifted products."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    analog_memory_donors,
    analog_memory_local,
    analog_memory_raw,
    novel_parent_graphs,
    novel_parent_select,
    observed_bridge,
    observed_bridge_release,
    observed_sites,
)
from scripts.discovery import (
    observed_bridge_issue as base,
)
from scripts.discovery import (
    observed_physical_extend as ext,
)
from scripts.discovery import (
    observed_physical_products as products,
)
from scripts.discovery import (
    observed_physical_resolve as resolve,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = analog_memory_raw.ROOT / "counterfactual"
DRAWINGS = "0732d490cbbafaeb1b3098648d5d38554f2108b51b5be1f9c8e64ab92e5de45e"


def contract():
    return dict(
        schema="casmi.discovery.measured.parent.v1",
        selection=novel_parent_graphs.PIN,
        original=observed_bridge_release.PINS,
        extend=products.EXTENDED,
        products=resolve.PIN,
        native=base.GRAPH_PIN,
        donors=analog_memory_local.DONORS,
        drawings=DRAWINGS,
        producer=data.digest(__file__),
        promotion=False,
        source={
            m.__name__: data.digest(m.__file__)
            for m in (
                ext,
                base,
                observed_bridge,
                observed_sites,
                analog_memory_donors,
                novel_parent_graphs,
                novel_parent_select,
            )
        },
    )


def subset(archive, wanted):
    src = np.flatnonzero(np.isin(archive.rows, wanted))
    src = src[np.argsort(archive.rows[src])]
    width = archive.cut_off[src + 1] - archive.cut_off[src]
    cut_off = np.r_[np.int32(0), width.cumsum(dtype=np.int32)]
    item = np.arange(cut_off[-1]) + np.repeat(archive.cut_off[src] - cut_off[:-1], width)
    return SimpleNamespace(
        sid=archive.rows[src],
        sites=archive.sites[src],
        whole=archive.whole[src],
        cut_off=cut_off,
        cuts=archive.cuts[item],
        mask=archive.mask[item],
    )


def previous(module, pin):
    path = module.ROOT / "inputs"
    b = (path / "receipt.json").read_bytes()
    require(hashlib.sha256(b).hexdigest() == pin, "wrong shared projection")
    doc = json.loads(b)
    require(doc["binding"] == module.proof(), "changed input provenance")
    with (path / "drawing.npz").open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == doc["drawing"]["sha256"], "changed physical rows"
        )
        f.seek(0)
        with np.load(f, allow_pickle=False) as inputs:
            return SimpleNamespace(**dict(inputs))


def prepare(scope):
    target = ROOT / "inventory"
    require(not target.exists(), "parent release already issued")
    ROOT.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    spec = contract()
    doc, rows = novel_parent_select.load(novel_parent_graphs.PIN)
    sid = np.unique(np.r_[-1, rows["sid"]]).astype(np.int32)
    spectral = np.unique(rows["sid"][rows["anchor"] >= 0])
    src = subset(analog_memory_donors.load(analog_memory_local.DONORS), sid)
    require(np.isin(spectral, src.sid).all(), "wrong donor graph orientation")
    sources = [src]
    for role in ext.ROLES:
        old, _ = base._open(base.ROOT / role, observed_bridge_release.PINS[role], base.binding(role))
        sources.append(SimpleNamespace(**old))
    sources.extend((previous(ext, products.EXTENDED), previous(products, resolve.PIN)))
    missing = sid[1:]
    for table in sources:
        missing = np.setdiff1d(missing, table.sid, assume_unique=True)
    require(
        len(sid) == doc["parents"] + 1 and np.all(missing < observed_sites.PHYSICAL), "unknown literal parent"
    )
    stats = dict(
        open_s=perf_counter() - start,
        physical=len(sid) - 1,
        original=len(sid) - 1 - len(missing),
        spectral=len(spectral),
        new=len(missing),
    )
    print("Read", stats, flush=True)
    begin = perf_counter()
    if len(missing):
        extra = np.r_[np.int32(-1), missing]
        with TemporaryDirectory(dir=ROOT) as tmp:
            cached, timing = base._cache(Path(tmp), missing)
            sites, inv = observed_bridge.drawings(base.GRAPH, extra, base.GRAPH_PIN, cached=cached)
        sources.append(
            SimpleNamespace(
                sid=extra, sites=sites, cut_off=inv.cut_off, whole=inv.whole, cuts=inv.cuts, mask=inv.mask
            )
        )
        stats["cache"] = timing
    stats["fresh_s"] = perf_counter() - begin
    value = ext.inventory(sid, sources)
    del value.sites
    stats.update(
        cuts=len(value.cuts), max_cuts=int(np.diff(value.cut_off).max()), elapsed_s=perf_counter() - start
    )
    require(contract() == spec, "changed physical producer")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "inventory"
        stage.mkdir()
        np.savez(stage / "axis.npz", **vars(value))
        record = dict(
            header=spec,
            stats=stats,
            sha256=data.digest(stage / "axis.npz"),
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        stage.rename(target)
    print(data.digest(target / "receipt.json"), stats, flush=True)


def load(pin):
    root = ROOT / "inventory"
    require(
        root.resolve() == Path.cwd() / root
        and not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"receipt.json", "axis.npz"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "untrusted physical projection",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "unknown inventory")
    proof = json.loads(raw)
    require(proof["header"] == contract(), "wrong assignment source")
    with (root / "axis.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == proof["sha256"], "changed physical choices")
        f.seek(0)
        with np.load(f, allow_pickle=False) as fields:
            return SimpleNamespace(**dict(fields))


if __name__ == "__main__":
    with usage.Scope() as scope:
        prepare(scope)
    print(usage.process(), scope.report())
