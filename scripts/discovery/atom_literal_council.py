"""Full-context and v13-prefix evaluation on signed H1 and NP500 positions."""

import argparse

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_council_issue as council
from scripts.discovery import atom_literal_prefix as prefix
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

issued = prefix.issued
ROOT = issued.ROOT
ARMS = ("atom", "global", "intact", "independent", "uniform", "isolated")
PINS = dict(
    h1="7f7cc48d0fc2bf85dcbdde58fc9adc73d70c1480fc5f7495ab592d379fbde6ba",
    np500="6acd10521ab92ac09ac430169c291224ef4fae6ddd699efef8232a35d2354c74",
)


def incumbent(name):
    doc = read_receipt(ROOT / f"{name}_v13.json", PINS[name])
    require(
        doc["exchange"] == prefix.EXCHANGE
        and doc["code"] == digest(prefix.__file__)
        and doc["panel"] == name
        and tuple(doc["hashes"]) == prefix.EXPECTED[name]
        and not doc["allow_promotion"]
        and not doc["allow_evaluation"],
        "wrong incumbent tape",
    )
    x = issued.archive.load(ROOT / f"{name}_v13.npz", doc["sha256"])
    require(
        x.positions.shape == x.top.shape == (len(x.qid), 15)
        and np.all(x.top >= 0)
        and np.all(x.owner[x.top] == np.arange(len(x.qid))[:, None])
        and sha(x.score) == doc["hashes"][0],
        "invalid prefix",
    )
    return x


def binding(pin):
    return dict(
        reader=digest(council.__file__),
        code=digest(__file__),
        fit=pin,
        trainer=council.train.binding(),
        pairs=issued.PAIRS,
        prefix=PINS,
        arms=list(ARMS),
        views=council.emit.quadrature.VIEWS,
    )


@torch.inference_mode()
def run(pin, scope):
    net = council.load_model(pin)
    spec = binding(pin)
    arrays = {}
    for name, (x, menu, table, loc, _depth) in issued.inputs.axes(issued.PAIRS).items():
        base = incumbent(name)
        require(
            np.array_equal(x.owners, base.qid)
            and np.array_equal(loc[0], base.owner)
            and np.array_equal(np.ravel_multi_index(loc, menu.valid.shape)[base.top], base.positions),
            "incorrect owner, slot or drawing",
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            views = council.emit.encode(net, x)
        full = council.predict(net, menu, views, table)
        top = council.predict(net, menu, views, table, base.positions)
        require(
            full.shape == (6, *menu.valid.shape) and top.shape == (6, len(base.qid), 15), "invalid scores"
        )
        for arm, a, b in zip(ARMS, full, top, strict=True):
            arrays[name + "_" + arm] = a[loc]
            arrays[name + "_prefix_" + arm] = b
        print(name, full.shape, top.shape, flush=True)
    require(spec == binding(pin), "reader drift")
    payload = issued.archive.save(ROOT / "council.npz", **arrays)
    issued.archive.publish(
        ROOT / "council.json",
        scope,
        binding=spec,
        sha256=payload,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        run(parser.parse_args().pin, scope)
