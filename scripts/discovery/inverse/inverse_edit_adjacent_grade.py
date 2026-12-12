"""Historical grade of adjacent rank crossings supported by shared measured parents."""

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import inverse_edit_adjacent as issue
from scripts.discovery import inverse_edit_movement_grade as grade
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "3201d875ac67abb5266072ba8aa99443b5dfdf36665643d79695ef3713e0edd2"
m = issue.m


def run():
    doc = m.read_receipt(m.ROOT / "adjacent.json", PIN)
    receipt = m.read_receipt(m.ROOT / "movement.json", issue.PIN)
    require(
        doc["operator"] == digest(issue.__file__)
        and doc["pin"] == issue.PIN
        and receipt["binding"] == m.binding(),
        "wrong issue",
    )
    with np.load(m.d.checked(m.ROOT / "adjacent.npz", doc["file"])) as f:
        y = dict(f)
    ids = y["ids"]
    require(sha(ids) == receipt["owners"], "misaligned owners")
    x = m.load()
    owner = x["owner"]
    panel = grade.audit.align(np.sort(ids))
    panel = panel[np.searchsorted(panel["owner"].to_numpy(), ids)]
    true = x["keys"] == panel["truth_key"].to_numpy().astype("S14")[owner]
    cells = grade.audit.cells(panel)
    masks = {k: cells[k] for k in ("all", "v13_C1C2", "c3")}
    rr = {}
    rank = np.arange(len(owner)) + 1 - np.searchsorted(owner, owner)
    for k in doc["orders"]:
        ix = y[k]
        require(
            np.array_equal(owner[ix], owner) and np.array_equal(np.sort(ix), np.arange(len(ix))),
            "foreign order",
        )
        rr[k] = np.bincount(owner, weights=true[ix] / rank, minlength=len(ids))
    require(np.allclose(rr["base"], panel["v13_raw_window"].to_numpy(), rtol=0, atol=1e-12), "wrong baseline")
    pairs = [(a + "_forward", b) for a in ("base", "spectral") for b in (a, a + "_inverted")]
    summary = grade.audit.judge.system_grade.intervals(
        panel["merged_family"].to_numpy(), masks, rr, pairs, draws=8192
    )
    summary["changes"] = {
        a: dict(
            up=int((rr[a] > rr[b]).sum()),
            down=int((rr[a] < rr[b]).sum()),
            first_gain=int(((rr[a] == 1) & (rr[b] < 1)).sum()),
            first_loss=int(((rr[a] < 1) & (rr[b] == 1)).sum()),
        )
        for a, b in pairs[::2]
    }
    summary["binding"] = dict(
        source=digest(__file__),
        issue=PIN,
        ledger=grade.audit.hist.SHA,
        scoring=digest(grade.audit.judge.system_grade.__file__),
    )
    print(
        summary["scores"]["exact"],
        summary["changes"],
        {k: v["exact"] for k, v in summary["contrasts"].items()},
    )
    return summary


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    m.d.io.stamp(m.ROOT / "adjacent_grade.json", report)
