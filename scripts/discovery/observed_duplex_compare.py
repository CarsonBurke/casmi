"""Compare isolated Duplex proposals with independent C and W acquisition and reprice."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_duplex_verify as observed
from scripts.discovery import observed_search
from scripts.discovery import observed_writer_verify as audit
from scripts.discovery import observed_writer_visible as ref
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest, sha

C = observed.ROOT.parent / "discovery_duplex_completion_20261212/test"
W = observed.ROOT.parent / "discovery_duplex_donors_20261212/visible"


def compare(result, completion, donor):
    source = json.loads(verified(observed.OUT / "result.json", result))
    require(
        source["release"] == observed.SEAL and digest(observed.OUT / "submission.csv") == source["sha256"],
        "wrong issue",
    )

    def read(key):
        return ref.load(observed.OUT / (key + ".npz"), source["paths"][key])

    menu = read("catalogue")
    owners = sha(menu.ids)
    cd = json.loads(verified(C / "rank.json", completion))
    wd = json.loads(verified(W / "acquire.json", donor))
    require(cd["owners"] == owners and wd["owners"] == [owners] and cd["role"] == "test", "different owners")
    c = ref.load(C / "proposals.npz", cd["proposals"])
    w = ref.load(W / "test.npz", wd["reports"]["test"]["sha256"])
    checks = {}
    for channel, expected in [("c", c), ("w", w)]:
        checks[channel] = {
            k: audit.contrast(channel, k, x, getattr(expected, k)) for k, x in vars(read(channel)).items()
        }
    require(all(v["accepted"] for fields in checks.values() for v in fields.values()), str(checks))
    data, drawn, decision = read("inputs"), read("drawing"), read("decision")
    posterior = ref.joint.posterior(
        observed_search.catalogue(),
        menu,
        data.base,
        data.absolute,
        c,
        w,
        drawn,
        data.alias,
        data.effects,
        ref.scalar.PARAMETERS,
    )
    price = posterior.price("external")
    checks["decision"] = audit.contrast("decision", "price", decision.price, price)
    order = np.argsort(-price, axis=1, kind="stable")
    require(
        checks["decision"]["accepted"]
        and np.array_equal(order[:, :25], decision.order)
        and np.array_equal(order, np.argsort(-decision.price, axis=1, kind="stable")),
        "changed ranking",
    )
    return dict(issue=result, completion=completion, donor=donor, checks=checks, ranks=int(order.size))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("result", "completion", "donor"):
        parser.add_argument(key)
    with usage.Scope() as scope:
        report = compare(**vars(parser.parse_args()))
    report.update(code=digest(__file__), scope=scope.report(), usage=usage.process())
    observed.write("compare", report)
