"""Pre-issue conditional odds for the two exposed deployment-only diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import conditional_native as portable
from scripts.discovery import deployment_regate_density as density
from scripts.discovery import deployment_regate_reader as reader
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_regate_20261212")
READER = "2b34a41c1e5984f3f9fe93e099396ab161f9a64a8ce5f9ce5fedf6082c765884"
SHIFT = "2fa957495010f877783619a5eae86c01984e4e5f70f14e2e87c9cea4bbf5237f"
PORTABLE = "0e8cbd6eded1eef7ab115a8a745d903e7171da138df7b489f04d822ab2fc1ffc"
MODES = ("unchanged", "half", "cross")
ROLES = ("history", "prospective")
CONFIGS = (
    ("balanced", "like", "D"),
    ("balanced", "like", "compact"),
    ("balanced", "like", "none"),
    ("structure", "like", "D"),
    ("structure", "like", "none"),
    ("mixed", "like", "D"),
    ("mixed", "like", "none"),
    ("balanced", "geometry", "D"),
    ("balanced", "mixed", "D"),
    ("balanced", "balanced", "D"),
    ("balanced", "dual", "D"),
)
BOUNDS = dict(
    deployment_only=True,
    allow_training=False,
    allow_evaluation=False,
    allow_protected_comparison=False,
    allow_promotion=False,
)


def binding():
    require(
        sha(portable.__file__) == PORTABLE
        and reader.gate.coefficients()["joint"] == portable.NATIVE
        and reader.ARMS == ("structure", "mixed", "balanced")
        and reader.ROLES == ROLES,
        "changed reader scope or native coefficient",
    )
    return dict(
        code=sha(__file__),
        reader=READER,
        density=SHIFT,
        orders=reader.support.ORDER,
        portable=PORTABLE,
        roles=list(ROLES),
        modes=list(MODES),
        cases=[list(k) for k in CONFIGS],
        **BOUNDS,
    )


def inputs():
    orders, effects, record = reader.load(READER)
    shifts, identity = density.load(SHIFT, orders)
    require(
        record["binding"]["deployment_only"]
        and identity["binding"]["deployment_only"]
        and not record["binding"]["allow_evaluation"]
        and not identity["binding"]["allow_evaluation"],
        "wrong authority",
    )
    return orders, effects, shifts


def components(arrays, role, arm, model, offset):
    orders, effects, shifts = arrays
    require(role in ROLES and (arm, model, offset) in CONFIGS, "unregistered condition")
    m = orders[role][arm][0]["products"]
    base = m.scores if offset == "none" else m.scores + shifts[role][arm][offset]
    delta = effects[role][arm]["products"][model]
    if model in reader.REPEAT:
        delta = delta[0]
    require(
        delta.shape == base.shape
        and delta.dtype == np.float32
        and np.array_equal(m.valid, m.groups >= 0)
        and np.array_equal(m.valid, m.sid >= 0),
        "wrong reader layout",
    )
    return m, base, delta


def support(m):
    return {k: reader.sha(getattr(m, k)) for k in ("groups", "positions", "sid", "native", "scores")}


def matrices(arrays, role):
    for arm, model, offset in CONFIGS:
        m, base, delta = components(arrays, role, arm, model, offset)
        label = f"{arm}.{model}.{offset}"
        for mode in MODES:
            price = portable.price(m.groups, m.native, base, delta, mode)
            if mode == "unchanged":
                prior = reader.prices(m, arrays[1][role][arm]["products"], base=base)
                require(np.array_equal(price, prior[model]), "failed original posterior")
            yield label + "." + mode, m, price


def describe(arrays, role):
    checks = {}
    for name, m, values in matrices(arrays, role):
        checks[name] = dict(prices=reader.sha(values), slots=support(m))
    require(len(checks) == 33, "incomplete conditions")
    return checks


def prepare():
    cfg = binding()
    arrays = inputs()
    begin = perf_counter()
    prices = {r: describe(arrays, r) for r in ROLES}
    return dict(binding=cfg, reports=prices, seconds=perf_counter() - begin)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    dest = ROOT / "issue.json"
    require(not dest.exists(), "existing registration")
    with usage.Scope() as scope:
        result = prepare()
    result.update(scope=scope.report(), process=usage.process())
    with dest.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sha(dest), result["seconds"], result["process"], result["scope"])
