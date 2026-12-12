"""Test whether a top catalogue answer should yield to a structural neighbour."""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import paired, require


def nominee(order):
    """One proposal before seeing any label. Ignore non-catalogue incumbents."""
    if order[0].source == "db":
        return next((i for i, r in enumerate(order) if r.source != "db"), None)
    return None


def proposals(order, chemistry):
    j = nominee(order)
    if j is None:
        return {}
    x, y = order[0].smiles, order[j].smiles
    if chemistry.formula[x] != chemistry.formula[y]:
        return {}
    result = {"formula": j}
    if chemistry.one_end(x, y):
        result["bridge"] = j
    return result


def evaluate(panel, orders, chemistry, base):
    # Grade only after producing all proposals.
    ranked = [orders[u] for u in panel["uid"]]
    actions = [proposals(order, chemistry) for order in ranked]
    scores = {"direct": base}
    mask = panel["masked_c3"].to_numpy()
    np_pool = panel["pool"].to_numpy() == "np"
    cells = {
        "np": mask & np_pool,
        "e180": mask & ~np_pool,
        "np99": ~mask & np_pool,
        "other": ~mask & ~np_pool,
        "v13_C1C2": ~mask,
        "c3": mask,
        "v13_C3": (panel["v13_cls"] == "C3").to_numpy(),
    }
    require(
        [int(x.sum()) for x in cells.values()] == [97, 141, 99, 508, 607, 238, 238], "wrong damage controls"
    )
    for name in ("formula", "bridge"):
        fired = np.zeros(len(base), bool)
        y = base.copy()
        for i, (order, action, truth) in enumerate(zip(ranked, actions, panel["truth_key"], strict=True)):
            if name not in action:
                continue
            j = action[name]
            fired[i] = True
            if order[0].key == truth:
                y[i] = 1 / (j + 1) if j < 25 else 0.0
            if order[j].key == truth:
                y[i] = 1.0
        scores[name] = y
        for cell, m in cells.items():
            print(
                "swap",
                name,
                cell,
                int(fired[m].sum()),
                int((y[m] > base[m]).sum()),
                int((y[m] < base[m]).sum()),
            )
    result = paired(
        panel["family"].to_numpy(), cells, scores, [("formula", "direct"), ("bridge", "direct")], draws=8192
    )
    for name, values in result["contrasts"].items():
        print("control", name, {k: v for k, v in values.items() if k not in ("v13_C3", "v13cond")})
    return result
