"""Free physical increments on novel exchanges without any score-side metadata."""

import argparse
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_k2_price as cost
from scripts.discovery import rel_completion_raw_shift_physical as projection
from scripts.discovery.frontier_real import require

ROOT = projection.ROOT


def binding(pin):
    return dict(
        projection=pin,
        code=grammar.digest(__file__),
        policy=cost.binding(pin),
        allow_promotion=False,
        oracle_inventory=False,
    )


def issue(pin):
    t = perf_counter()
    nets = cost.setup()
    ready = perf_counter()
    prices = {}
    reports = {}
    for role in projection.ROLES:
        before = perf_counter()
        v, slots, second = projection.load(pin, role)
        stage = perf_counter()
        z, info = cost.apply(nets, v, second)
        require(z.shape[1:] == slots.shape, "unmatched H physical increments")
        info.update(owners=grammar.sha(v.source.owners), slots=grammar.sha(slots), load_s=stage - before)
        prices[role] = z
        reports[role] = info
        print(role, info, flush=True)
        del v, second
    path = ROOT / "effects.npz"
    with path.open("xb") as f:
        np.savez(f, **prices)
    return dict(binding=binding(pin), sha=grammar.digest(path), reports=reports, model_s=ready - t)


def load(pin):
    d = source.read_receipt(ROOT / "effects.json", pin)
    require(d["binding"] == binding(d["binding"]["projection"]), "foreign physical policy")
    with np.load(checked(ROOT / "effects.npz", d["sha"]), allow_pickle=False) as f:
        return dict(f), d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs")
    args = p.parse_args()
    with usage.Scope() as scope:
        doc = issue(args.inputs)
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc)
    grammar.stamp(ROOT / "effects.json", doc)
