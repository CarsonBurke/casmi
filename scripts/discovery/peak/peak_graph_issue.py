"""Replay a frozen peak reader on the two exposed raw products axes without labels."""

import argparse
import json

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_innovation_prices as baseline
from scripts.discovery import observed_physical_resolve, peak_graph_fit, peak_graph_marks
from scripts.discovery import peak_graph_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = inputs.ROOT
BASE = "77d3531cc7a1d6cbdaecb7842d09243997ea63e0d42c8e7deaaed1fe09eb8296"
ARMS = ("scalar", "reader", "no_marks", "no_sites")
ROLES = ("history", "prospective")


def prior():
    path = baseline.ROOT / "prices.json"
    require(digest(path) == BASE, "changed 40515/16 prices")
    proof = json.loads(path.read_bytes())["proof"]
    require(
        proof["fit"] == peak_graph_marks.FIT and proof["issuer"] == digest(baseline.__file__),
        "changed price basis",
    )
    trial = baseline.event.trial(baseline.TRIAL)
    raw, doc = baseline.direct.load(trial, proof["fit"], proof["raw"])
    for role in ROLES:
        menus, _ = baseline.menus(role, doc["reports"][role])
        m = menus["products"]
        physical = raw[role]["products"][baseline.ARMS.index("scalar")]
        reference = proof["reports"][role]
        prices = baseline.correction.price(
            m.groups, m.weighted, m.scores, physical, proof["coefficients"]["scalar"]
        )
        rows = reference["policies"]["products"]
        marks = inputs.proof(role)
        require(
            sha(prices) == rows["scores"]["scalar"]
            and sha(m.sid) == rows["rows"] == marks["rows"]
            and sha(m.groups) == rows["groups"]
            and reference["owners"] == marks["owners"]
            and sha(physical) == marks["witness"],
            "mismatched product row",
        )
        yield role, menus, prices, marks


def reader(pin):
    p = ROOT / "train.json"
    require(digest(p) == pin, "wrong fit receipt")
    doc = json.loads(p.read_bytes())
    cfg = doc["policy"]
    path = ROOT / "reader.pt"
    require(
        cfg["trainer"] == digest(peak_graph_fit.__file__)
        and cfg["inputs"] == digest(inputs.__file__)
        and cfg["model"] == digest(peak_graph_fit.model.__file__)
        and cfg["marks"] == inputs.PINS["fit"]
        and digest(path) == doc["weights"],
        "changed training assets",
    )
    net = peak_graph_fit.model.Reader(cfg["width"], cfg["depth"]).cuda().eval()
    net.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    return net


def data(role, menu, prices, doc):
    source = observed_physical_resolve.load(role)["products"].source
    require(
        sha(source.owners) == doc["owners"]
        and sha(source.values) == doc["peaks"]
        and sha(source.sites) == doc["sites"]
        and sha(source.index) == doc["index"]
        and np.array_equal(source.sid[source.index], menu.sid),
        "changed graph or scan assignments",
    )
    return inputs.Table(
        inputs.codes(source.sites),
        inputs.upload(source.index),
        inputs.upload(source.values),
        inputs.marks(role, doc),
        inputs.upload(prices.astype(np.float32)),
    )


def supported(ions, index):
    return (ions[..., 0] > 0).any(1) & (index > 0).any(1)


@torch.no_grad()
def corrections(net, table):
    rows = supported(table.ions, table.index).nonzero().flatten()

    def predict(erase):
        result = torch.zeros_like(table.price)
        if not rows.numel():
            return result.cpu().numpy()
        for block in rows.split(peak_graph_fit.BATCH):
            ions, sites, marks, price, available = table.batch(block)
            if erase:
                marks.zero_()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result[block] = net(ions, sites, marks, price, available)
        return result.cpu().numpy()

    full = predict(False)
    no_marks = predict(True)
    word = net.word.clone()
    net.word.zero_()
    no_sites = predict(False)
    net.word.copy_(word)
    return (full, no_marks, no_sites), len(table.price) - len(rows)


def run(pin):
    peak_graph_fit.refit_model.configure()
    net = reader(pin)
    proofs = {}
    for role, menus, prices, doc in prior():
        m = menus["products"]
        table = data(role, m, prices, doc)
        delta, skipped = corrections(net, table)
        del table
        scores = np.stack((prices, *(prices + d for d in delta)))
        require(np.isfinite(scores).all() and not scores[:, ~m.valid].any(), "invalid scores")
        path = ROOT / f"{role}.npz"
        with path.open("xb") as f:
            np.savez(f, scores=scores, sid=m.sid, groups=m.groups)
        proofs[role] = dict(
            scores=sha(scores),
            rows=sha(m.sid),
            groups=sha(m.groups),
            owners=doc["owners"],
            archive=digest(path),
            no_support=skipped,
        )
    return dict(roles=proofs, base=BASE, fit=pin, arms=ARMS, program=digest(__file__), marks=inputs.PINS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        report = run(parser.parse_args().pin)
    report.update(
        scope=scope.report(), process=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    path = ROOT / "issue.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report)
