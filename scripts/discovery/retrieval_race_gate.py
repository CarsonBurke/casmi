"""Regenerate exact physical products prefixes for each production reader, before grading."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import duplex_regate as previous
from scripts.discovery import retrieval_race_raw as source
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = source.train.ROOT / "gate"
gate = previous.gate
io = previous.io
DUPLEX = "ba1c386eadfcf12b4dd27a8784785d854369d3a32f12a3cef74b58b4a20fe1ce"
MODELS = (*source.ARMS, "three", "four")
ORDERS = previous.ORDERS


def contract(fit, pin, role):
    require(role in source.ROLES, "ineligible role")
    return dict(
        role=role,
        fit=fit,
        issue=pin,
        duplex=DUPLEX,
        code=digest(__file__),
        inputs=source.contract(fit),
        gate=gate.binding(),
        rank=digest(gate.early.__file__),
        models=list(MODELS),
        orders=list(ORDERS),
        beta=previous.BETA,
    )


def proposals(prices, duplex):
    for key in source.ARMS:
        yield key, prices[key]
    avg = np.empty_like(duplex)
    np.add(prices["free"], prices["rank"], out=avg)
    avg += prices["adaptive"]
    yield "three", avg / 3
    avg += duplex
    avg /= 4
    yield "four", avg


def run(scope, fit, pin, role):
    proof = contract(fit, pin, role)
    bank, layout, prices, _ = source.load_full(role, fit, pin)
    old = json.loads(checked(previous.ROOT / "receipt.json", DUPLEX).read_bytes())
    duplex = source.control.load(role, old["fit"], old["issue"])
    prior = previous.load(role, DUPLEX)["products"]
    require(
        sha(bank.ids) == old["reports"][role]["owners"] and len(duplex) == layout.offsets[-1],
        "old model axis",
    )
    sweep = previous.release.IssuingSweep()
    require(sweep.coeffs["joint"] == previous.BETA, "changed calibration")
    products = gate.search.adjustments(role, bank.search.routes)["products"]
    graph = sweep.read(role)
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        results = {}
        for name, native in proposals(prices, duplex):
            start = perf_counter()
            batch, audit = gate.early.order(
                bank,
                layout,
                native[None],
                graph,
                sweep.public,
                previous.BETA,
                sweep.certs,
                sweep.resolve,
                arms=ORDERS,
                adjustment={"products": products},
            )
            require(np.array_equal(batch["scores"][1], batch["gate"][1]), "products gate disagreement")
            m = gate.menu({k: batch[k][1] for k in gate.FIELDS})
            previous.release.boundary({"products": m}, layout.offsets)
            _, support = previous.project(prior, m, native)
            late = gate.menu({k: batch[k][0] for k in gate.FIELDS} | {"scores": batch["gate"][0]})
            previous.release.boundary({"late": late}, layout.offsets)
            payload = io.save(stage / f"{name}.npz", **batch)
            results[name] = dict(
                payload=payload, audit=audit, support=support, seconds=perf_counter() - start
            )
            print(role, name, results[name], usage.process(), flush=True)
        require(proof == contract(fit, pin, role) and not (ROOT / role).exists(), "source drift")
        io.publish(
            stage / "receipt.json",
            scope,
            contract=proof,
            results=results,
            extensions=sweep.extensions,
            owners=sha(bank.ids),
        )
        stage.rename(ROOT / role)


def load(role, pin):
    root = ROOT / role
    doc = json.loads(checked(root / "receipt.json", pin).read_bytes())
    c = doc["contract"]
    require(c == contract(c["fit"], c["issue"], role) and not doc["promotion"], "changed deployment orders")
    out = {"duplex": previous.load(role, DUPLEX)}
    for name in MODELS:
        x = io.load(root / f"{name}.npz", doc["results"][name]["payload"])
        out[name] = {
            order: gate.menu({k: getattr(x, k)[i] for k in gate.FIELDS}) for i, order in enumerate(ORDERS)
        }
        out[name]["late"].scores = x.gate[0]
    # Recover the late selection prices, not the later re-scoring of that menu.
    baseline = io.load(
        previous.ROOT / role / "gate.npz",
        json.loads(checked(previous.ROOT / "receipt.json", DUPLEX).read_bytes())["reports"][role]["payload"],
    )
    out["duplex"]["late"].scores = baseline.gate[0]
    return out, doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=source.ROLES)
    p.add_argument("--fit", required=True)
    p.add_argument("--issue", required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        run(scope, args.fit, args.issue, args.role)
