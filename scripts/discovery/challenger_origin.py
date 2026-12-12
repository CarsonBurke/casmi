"""Remove origin from challenger and baseline models on the sealed panels."""

import argparse
import json

import numpy as np

from scripts.discovery import challenger_stress as c

PINS = dict(
    w1="42a04b8abf33981d1b4b46752516170da895a41c9d1186685d785449b4d1a768",
    h1="832ac6b5997a32c69bfd571dfadcd21997d5c1bc3e33c6695d935480fdd361c4",
    np500="c2f74d1b29de17baa4a932d02e401ba48024f09a56f3baf51177428a2889b845",
)


def run(panel):
    doc = c.read_receipt(c.ROOT / (panel + ".json"), PINS[panel])
    c.require(c.digest(c.__file__) == doc["program"], "changed parent")
    hashes, ranks, scores, take, member, formula, w, family, c3 = c.inputs(panel)
    c.require(hashes == doc["input_hashes"], "changed input")
    y = ranks["v13"]
    base = c.credit(y)
    tail = (y > 1) & (y <= 25)
    paid = base > 0
    listed = member[np.arange(len(w)), (y - 1).clip(0, 24)]
    f = c.features(scores, take, member, formula)
    joint = np.concatenate(
        [f["base"], *(f[k][:, :, -1:] for k in ("race", "grounded", "segment") if k in f)], axis=2
    )
    rr = {}
    loss = {}
    for name, a in dict(
        base=f["base"], no_source=f["base"][:, :, [0, 1, 3]], joint_no_source=np.delete(joint, 2, axis=2)
    ).items():
        r, losses, _, pin = c.conditional(a, take, y, family)
        rr[name] = c.credit(r)
        loss[name] = losses
        if name == "base":
            c.require(pin == doc["cross"]["base"]["order"], "changed predictions")

    def summary(a, keep):
        contrast = dict(source=a["base"] - a["no_source"], joint=a["joint_no_source"] - a["no_source"])
        if a is rr:
            contrast["no_source_v13"] = a["no_source"] - base
        return dict(
            zip(contrast, c.intervals(w, family, c3, np.stack(list(contrast.values()), 1), keep), strict=True)
        )

    return dict(
        parent=PINS[panel],
        panel=panel,
        listed_paid=int((paid & listed).sum()),
        rr={k: float(w @ v) for k, v in rr.items()},
        delta=summary(rr, np.ones_like(paid)),
        loss_delta=summary(loss, paid),
        prefix={k: c.scenario(w, tail, base, y <= k) for k in (2, 3, 5, 10, 15, 25)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=PINS)
    panel = parser.parse_args().panel
    code = c.digest(__file__)
    with c.usage.Scope() as scope, c.threadpool_limits(limits=1):
        out = run(panel)
    c.require(c.digest(__file__) == code, "source changed")
    out.update(
        program=code,
        process=c.usage.process(),
        scope=scope.report(),
        allow_evaluation=False,
        allow_promotion=False,
    )
    text = json.dumps(out, indent=2, allow_nan=False)
    path = c.ROOT / (panel + "_origin.json")
    with path.open("x") as f:
        f.write(text)
    print(c.digest(path), out["delta"])
