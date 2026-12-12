"""Issue only the two new checkpoints on retained and cache-supported unused slots."""

import json
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import common_e, inverse_live, inverse_live_tail, panel_nested, refit_model
from scripts.discovery import inverse_live_issue as fixed
from scripts.discovery import rotation_grade_issue as rotation

ROOT = fixed.ROOT
FIT = "00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc"
TAIL = "50b75d4ea47991c78535992a0f7112e5d0118e9c59dc8abf03057173ce1f0f2d"
LOADER = "0a48d22d0ef97ebed7d4462d1ca44596076e05c1bed525f47062a19984e59d7d"
NAMES = ("catalogue", "pair")


def load_tail():
    doc = json.loads(checked(ROOT / "tail.json", TAIL).read_bytes())
    require(
        doc["retained"] == common_e.SLOTS
        and doc["usable"] == 88562
        and doc["issuer"] == common_e.sha(inverse_live_tail.__file__)
        and doc["allow_promotion"] is False,
        "unexpected tail release",
    )
    return checked(ROOT / "tail.npz", doc["sha256"])


def merge(p, tail):
    """Keep the model blind to original slots and restore both exact orders only on exit."""
    packed = np.concatenate((p.bits, tail["bits"]))
    unique, index = np.unique(packed.view(f"V{packed.shape[1]}").ravel(), return_inverse=True)
    draw = np.concatenate((p.drawing, tail["drawing"] + len(p.bits)))
    owner = np.concatenate((p.owner, tail["owner"]))
    order = np.argsort(owner, kind="stable")
    result = replace(
        p,
        bits=unique.view(np.uint8).reshape(-1, packed.shape[1]),
        drawing=index.ravel()[draw[order]],
        owner=owner[order],
    )
    result.validate()
    return result, np.argsort(order)


def main():
    path = ROOT / "rotation.npz"
    require(
        not path.exists() and common_e.sha(rotation.__file__) == LOADER, "existing issue or loader change"
    )
    with usage.Scope() as scope:
        t = perf_counter()
        refit_model.configure()
        with np.load(load_tail(), allow_pickle=False) as tail:
            projection, restore = merge(fixed.load()["pooled"], tail)
        models = rotation.load(panel_nested.Plan(), FIT)
        require(
            tuple(models) == NAMES and not set(models) & set(fixed.round_models.SMOOTH),
            "wrong rotation inputs",
        )
        auth = perf_counter() - t
        prices = {}
        secs = {}
        for name, model in models.items():
            start = perf_counter()
            prices[f"rot_{name}"] = inverse_live.score(model, projection)[restore]
            secs[name] = perf_counter() - start
        with path.open("xb") as f:
            np.savez(f, **prices)
    doc = dict(
        fit=FIT,
        tail=TAIL,
        features=fixed.FEATURES,
        slots=common_e.SLOTS,
        loader=LOADER,
        issuer=common_e.sha(__file__),
        original=common_e.sha(fixed.__file__),
        distinct=len(projection.bits),
        auth=auth,
        seconds=secs,
        wall=perf_counter() - t,
        usage=usage.process(),
        scope=scope.report(),
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
        sha256=common_e.sha(path),
    )
    receipt = ROOT / "rotation.json"
    with receipt.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(common_e.sha(receipt), doc)


if __name__ == "__main__":
    main()
