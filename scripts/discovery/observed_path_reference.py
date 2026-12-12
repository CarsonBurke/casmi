"""Test the standalone scorer against the unmodified path issuer at fixed production exposures."""

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import event_fit, observed_event, observed_two_channel, refit_model
from scripts.discovery import observed_physical_event_reference as old
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = old.base.ROOT / "path"
AUTHORITY = "5d9f251d00f167f12dd93b717c7909cc7772546432361541c65dcd806994e12c"
FIT = "cfe23ba5398d1f8a1020eda3b99a64f9204de6668c69148d3053fa3f98fff330"
COLUMNS = ("ring_off", "ring", "group", "exposure", "off", "hits", "isotope")


def source():
    root = old.base.ROOT / "reference"
    last = old.load(old.ROOT / "authority.json", AUTHORITY)
    prices = old.load(old.ROOT / "authority.npz", last["prices"])
    first = old.load(old.base.ROOT / "authority.json", last["control"])
    doc = old.load(root / "receipt.json", first["reference"])
    x = old.load(root / "profile.npz", doc["profile"])
    inv = old.load(root / "drawing.npz", doc["inputs"]["sha256"])
    raw = SimpleNamespace(
        index=x["raw"],
        values=x["ions"],
        menu=doc["menu"],
        role="test",
        policy="products",
        sha256=first["reference"],
        **inv,
    )
    require(
        np.array_equal(raw.sid[raw.index], prices["sid"]) and np.array_equal(x["scores"], prices["scores"]),
        "different policy",
    )
    virtual = old.channel.Conditional(source=raw, **{k: x[k] for k in old.ext.VIRTUAL})
    return virtual, prices


def seal(name, scope, **payload):
    path = ROOT / (name + ".json")
    with path.open("x") as f:
        json.dump(
            dict(
                **payload,
                control=AUTHORITY,
                driver=data.digest(__file__),
                usage=usage.process(),
                scope=scope.report(),
            ),
            f,
            indent=2,
            allow_nan=False,
        )
    print(path, data.digest(path))


def prepare(scope):
    ROOT.mkdir(parents=True, exist_ok=True)
    v, _ = source()
    stats = {}
    two = observed_two_channel.build(v, stats=stats)
    path = ROOT / "secondary.npz"
    with path.open("xb") as f:
        np.savez(f, **{k: getattr(two, k) for k in COLUMNS})
    stats.update(events=len(two.hits), primary=len(v.hits), bytes=path.stat().st_size)
    print(stats)
    seal("secondary", scope, stats=stats, sha256=data.digest(path))


def publish(pin, scope):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "workspace mismatch")
    doc = old.load(ROOT / "secondary.json", pin)
    require(doc["control"] == AUTHORITY and doc["driver"] == data.digest(__file__), "wrong reference")
    v, prices = source()
    p = old.load(ROOT / "secondary.npz", doc["sha256"])
    two = observed_two_channel.Inputs(**p, role=v.role, menu=v.menu, bridge=v.sha256, sha256=pin)
    run = observed_event.trial("path_reader_issue")
    proof = observed_event.proof(run, FIT)
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = event_fit.models(run.TRAIN, FIT)
    run.Table = lambda virtual: run.TRAIN.Physical(virtual, two, virtual.sites)
    z, stats = observed_event.physical.apply(run, nets, v)
    effect = observed_event.unique(run, z)[observed_event.arms(run).index("independent")]
    path = ROOT / "authority.npz"
    with path.open("xb") as f:
        np.savez(
            f, **dict(prices, environment=prices["final"], delta=effect, final=prices["scores"] + effect)
        )
    print(stats)
    seal(
        "authority",
        scope,
        proof=proof,
        secondary=pin,
        stats=stats,
        prices=data.digest(path),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("secondary", nargs="?")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.secondary:
            publish(args.secondary, scope)
        else:
            prepare(scope)
    print(usage.process(), scope.report())
