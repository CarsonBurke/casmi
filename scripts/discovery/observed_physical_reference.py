"""Offline physical parity reference. All receipts and query-specific values stay out of the package."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    analog_memory_test as visible,
)
from scripts.discovery import (
    observed_bridge_channel as channel,
)
from scripts.discovery import (
    observed_physical_extend as ext,
)
from scripts.discovery import (
    observed_physical_products as products,
)
from scripts.discovery import (
    observed_search_rank as gate,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_physical_20261212")
PREVIOUS = "e025b7138b7430b7853af454774e091fb4b03af0d45d602535890ab43926dd6f"


def prepare(scope):
    old = visible.load("full")
    menus, d = gate.load(products.PRODUCTS)
    n = menus["test"]
    m = n["products"]
    require(
        old.sha256 == PREVIOUS
        and old.menu == ext.EARLY
        and np.array_equal(old.sid[old.index], n["full"].sid)
        and data.sha(old.owners) == d["roles"]["test"]["owners"],
        "wrong visible policy",
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    root = ROOT / "reference"
    require(not root.exists(), "already sealed")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "reference"
        stage.mkdir()
        inv, info = ext.add_graphs(dict(test=np.r_[-1, m.sid.ravel()].astype(np.int32)), [old], stage)
        source = SimpleNamespace(
            **vars(inv), index=np.searchsorted(inv.sid, m.sid).astype(np.int32), values=old.values
        )
        v = channel.condition(source)
        require(np.array_equal(inv.sid[v.restore(v.index)], m.sid), "wrong overlay")
        path = stage / "profile.npz"
        np.savez(
            path,
            raw=source.index,
            ions=old.values,
            ids=old.owners,
            **{k: getattr(v, k) for k in ext.VIRTUAL},
            **{k: getattr(m, k) for k in gate.early.FIELDS if k != "sid"},
        )
        doc = dict(
            menu=products.PRODUCTS,
            source=PREVIOUS,
            inputs=info,
            profile=data.digest(path),
            events=len(v.hits),
            support=data.sha(m.sid),
            driver=data.digest(__file__),
            scope=scope.report(),
            usage=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
    print(data.digest(root / "receipt.json"), doc)


def prices(pin, scope):
    import torch

    from scripts.discovery import cleavage_issue, refit_model
    from scripts.discovery import observed_cleavage as core
    from scripts.discovery import observed_cleavage_issue as scoring

    root = ROOT / "reference"
    require(
        pin
        and data.digest(root / "receipt.json") == pin
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "different reference",
    )
    doc = json.loads((root / "receipt.json").read_bytes())
    require(
        doc["menu"] == products.PRODUCTS
        and doc["source"] == PREVIOUS
        and doc["driver"] == data.digest(__file__),
        "different source",
    )

    def arrays(name, sha):
        path = root / (name + ".npz")
        require(data.digest(path) == sha, "corrupt physical reference")
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = cleavage_issue.models(scoring.FIT)
    x = arrays("profile", doc["profile"])
    inv = arrays("drawing", doc["inputs"]["sha256"])
    raw = SimpleNamespace(index=x["raw"], values=x["ions"], **inv)
    virtual = channel.Conditional(source=raw, **{k: x[k] for k in ext.VIRTUAL})
    delta = core.increments(nets, raw, virtual)[1]
    sid = raw.sid[raw.index]
    require(data.sha(sid) == doc["support"] and not delta[sid < 0].any(), "changed physical support")
    final = core.applied(x["scores"], x["groups"], np.stack((delta, delta, delta))).cross[1]
    path = ROOT / "authority.npz"
    with path.open("xb") as f:
        np.savez(
            f,
            sid=sid,
            ids=x["ids"],
            native=x["native"],
            groups=x["groups"],
            positions=x["positions"],
            scores=x["scores"],
            delta=delta,
            final=final,
        )
    receipt = dict(
        reference=pin,
        driver=doc["driver"],
        fit=scoring.FIT,
        prices=data.digest(path),
        usage=usage.process(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        scope=scope.report(),
    )
    with (ROOT / "authority.json").open("x") as f:
        json.dump(receipt, f, allow_nan=False, indent=2)
    print(data.digest(ROOT / "authority.json"), receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile-pin")
    args = p.parse_args()
    with usage.Scope() as scope:
        if args.profile_pin:
            prices(args.profile_pin, scope)
        else:
            prepare(scope)
    print(usage.process(), scope.report())
