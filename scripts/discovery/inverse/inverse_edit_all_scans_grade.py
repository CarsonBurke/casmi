"""Compare FIT movement normalization at frozen historical acquisition selection."""

import sys

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import inverse_edit_all_scans as issue
from scripts.discovery import inverse_edit_movement_grade as grade
from scripts.discovery.refit_model_data import digest, require, sha

m = issue.m
PAIRS = (
    ("all_site", "base"),
    ("all_combined", "base"),
    ("all_combined", "spectral"),
    ("all_combined", "combined"),
    ("all_site", "site"),
)


def run(pin):
    doc = m.read_receipt(m.ROOT / "all_scans.json", pin)
    prior = m.read_receipt(m.ROOT / "movement.json", issue.PIN)
    require(doc["binding"] == issue.binding() and prior["binding"] == m.binding(), "changed treatment")
    with np.load(m.d.checked(m.ROOT / "all_scans.npz", doc["file"])) as f:
        y = dict(f)
    with np.load(m.d.checked(m.ROOT / "movement.npz", prior["file"])) as f:
        ids = f["ids"]
        y.update({k: f[k] for k in ("base", "spectral", "combined", "site")})
    require(sha(ids) == doc["owners"] == prior["owners"], "changed owners")
    panel = grade.audit.align(np.sort(ids))
    panel = panel[np.searchsorted(panel["owner"].to_numpy(), ids)]
    x = m.load()
    owner = x["owner"]
    true = x["keys"] == panel["truth_key"].to_numpy().astype("S14")[owner]
    rank = np.arange(len(owner)) + 1 - np.searchsorted(owner, owner)
    rr = {}
    for name, order in y.items():
        require(
            np.array_equal(owner, owner[order]) and np.array_equal(np.sort(order), np.arange(len(owner))),
            "invalid order",
        )
        rr[name] = np.bincount(owner, weights=true[order] / rank, minlength=len(ids))
    require(np.allclose(rr["base"], panel["v13_raw_window"].to_numpy(), rtol=0, atol=1e-12), "wrong grade")
    cells = grade.audit.cells(panel)
    masks = {k: cells[k] for k in ("all", "v13_C1C2", "c3")}
    report = grade.audit.judge.system_grade.intervals(
        panel["merged_family"].to_numpy(), masks, rr, PAIRS, draws=8192
    )
    report["binding"] = dict(
        issuer=pin,
        source=digest(__file__),
        ledger=grade.audit.hist.SHA,
        judge=digest(grade.audit.judge.system_grade.__file__),
    )
    print(report["scores"]["exact"], {k: v["exact"] for k, v in report["contrasts"].items()})
    return report


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run(sys.argv[1])
    report.update(process=usage.process(), scope=scope.report())
    m.d.io.stamp(m.ROOT / "all_scans_grade.json", report)
