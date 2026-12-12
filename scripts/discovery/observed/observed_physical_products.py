"""Signed incremental projection for the monomer product-evidence gate."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    observed_bridge_channel as channel,
)
from scripts.discovery import (
    observed_bridge_channel_release as overlays,
)
from scripts.discovery import (
    observed_bridge_issue as physical,
)
from scripts.discovery import (
    observed_early_release as early,
)
from scripts.discovery import (
    observed_physical_extend as ext,
)
from scripts.discovery import (
    observed_search,
)
from scripts.discovery import (
    observed_search_rank as gate,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

ROOT = ext.ROOT / "products"
PRODUCTS = "a0865ede1cf68a84c504eb1b13138ad5e497d3d2ec50982d031d2e2ada5df44e"
EXTENDED = "bac66d388b309eb4b38b90d79274653ed35d41eec6a176fe992372e0d9b21049"
SCORES = "2bae8fd39b8cb7944d84eabfa29218b6195ba9908c82a6f2301e0eaf8b28d649"


def proof():
    return dict(
        schema="casmi.observed.physical.products.v1",
        source=gate.binding(),
        products=PRODUCTS,
        old=ext.proof(),
        expanded=EXTENDED,
        overlay=overlays.PINS,
        prices=SCORES,
        driver=data.digest(__file__),
        allow_promotion=False,
    )


def recover(old, new):
    """Prefer *full* prices and consult old late prices only for otherwise novel exposures."""
    left = ext.alignment(old["full"], new)
    right = ext.alignment(old["late"], new)
    return np.where((left < 0) & (right >= 0), right + new.sid.shape[1], left).astype(np.int16)


def menus():
    initial, doc = early.load(ext.EARLY)
    offers, d = gate.load(PRODUCTS)
    for role in ext.ROLES:
        old = initial[role]["full"]
        require(
            doc["reports"][role]["owners"] == d["roles"][role]["owners"]
            and all(
                np.array_equal(getattr(old, k), getattr(offers[role]["full"], k)) for k in gate.early.FIELDS
            )
            and not np.isin(offers[role]["products"].sid, observed_search.exclusions(role)).any(),
            "different raw monomer population",
        )
    return {r: dict(**initial[r], products=offers[r]["products"]) for r in ext.ROLES}, doc


def project(scope):
    root = ROOT / "inputs"
    require(not root.exists() and not root.is_symlink(), "already released")
    binding = proof()
    ordered, doc = menus()
    extra, _ = ext.load(EXTENDED)
    old = {r: physical.load(r) for r in ext.ROLES}
    prior = {r: recover(m, m["products"]) for r, m in ordered.items()}
    want = {r: ext.requested(m["products"], prior[r]) for r, m in ordered.items()}
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        inv, info = ext.add_graphs(want, [extra[ext.ROLES[0]][1].source, *old.values()], stage)
        print(info, flush=True)
        details = {}
        for role in ext.ROLES:
            index = np.searchsorted(inv.sid, want[role]).astype(np.int32)
            owners = doc["reports"][role]["owners"]
            require(
                data.sha(old[role].owners) == owners and np.array_equal(inv.sid[index], want[role]),
                "wrong owner or inventory",
            )
            source = SimpleNamespace(index=index, values=old[role].values, **vars(inv))
            v = channel.condition(source)
            require(np.array_equal(v.restore(v.index), index), "changed incidence")
            path = stage / (role + ".npz")
            previous = prior[role]
            np.savez(path, index_raw=index, prior=previous, **{k: getattr(v, k) for k in ext.VIRTUAL})
            details[role] = dict(
                sha256=data.digest(path),
                owners=owners,
                menu=data.sha(ordered[role]["products"].sid),
                added=int(np.count_nonzero((previous < 0) & (index > 0))),
                late_reused=int(np.count_nonzero(previous >= index.shape[1])),
                audit=int(np.count_nonzero((previous >= 0) & (index > 0))),
                events=len(v.hits),
                virtual=len(v.index),
            )
        require(proof() == binding, "projection changed")
        receipt = dict(
            binding=binding, drawing=info, reports=details, scope=scope.report(), usage=usage.process()
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
        stage.rename(root)
    print(data.digest(root / "receipt.json"), details, flush=True)


def load(pin):
    root = ROOT / "inputs"
    require(root.resolve() == root.absolute() and data.digest(root / "receipt.json") == pin, "changed inputs")
    doc = json.loads((root / "receipt.json").read_bytes())
    require(doc["binding"] == proof() and tuple(doc["reports"]) == ext.ROLES, "different products")

    def arrays(name, info):
        path = root / (name + ".npz")
        buf = path.read_bytes()
        require(hashlib.sha256(buf).hexdigest() == info["sha256"] and not path.is_symlink(), "corrupt inputs")
        with np.load(io.BytesIO(buf), allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    drawings = arrays("drawing", doc["drawing"])
    result = {}
    for role, info in doc["reports"].items():
        x = arrays(role, info)
        source = SimpleNamespace(index=x.pop("index_raw"), **drawings)
        prior = x.pop("prior")
        v = channel.Conditional(source=source, **x)
        require(np.array_equal(v.restore(v.index), source.index), "different incidence")
        result[role] = (prior, v)
    return result, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        project(scope)
    print(usage.process(), scope.report())
