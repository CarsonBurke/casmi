"""Grade frozen measured-parent hypotheses on the exposed historical panel."""

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import inverse_edit_movement as m
from scripts.discovery import v13_scalar_audit as audit
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "59017045ec4e8d18dde8b14f19585d120eb7cc17bd19d46d5c005df7284d6a39"
CONTRASTS = (
    ("combined", "base"),
    ("combined", "spectral"),
    ("site", "base"),
    ("site", "reverse"),
    ("spectral", "base"),
    ("spectral", "presence"),
    ("presence", "base"),
)


def run():
    receipt = m.read_receipt(m.ROOT / "movement.json", PIN)
    require(receipt["binding"] == m.binding(), "changed motion")
    with np.load(m.d.checked(m.ROOT / "movement.npz", receipt["file"]), allow_pickle=False) as f:
        y = dict(f)
    x = m.load()
    ids = y["ids"]
    require(sha(ids) == receipt["owners"], "changed roster")
    panel = audit.align(np.sort(ids))
    panel = panel[np.searchsorted(panel["owner"].to_numpy(), ids)]
    owner = x["owner"]
    truth = panel["truth_key"].to_numpy().astype("S14")
    true = x["keys"] == truth[owner]
    n = len(ids)
    rr = {}
    rank = np.arange(len(owner)) + 1 - np.searchsorted(owner, owner)
    for name in receipt["orders"]:
        order = y[name]
        require(
            np.array_equal(owner[order], owner) and np.array_equal(np.sort(order), np.arange(len(owner))),
            "invalid order",
        )
        rr[name] = np.bincount(owner, weights=true[order] / rank, minlength=n)
    require(
        np.allclose(rr["base"], panel["v13_raw_window"].to_numpy(), rtol=0, atol=1e-12), "different grade"
    )

    def any_owner(rows):
        return np.bincount(owner[rows], minlength=n) > 0

    present = np.isin(np.arange(len(owner)), x["edges"][:, 0])
    cells = audit.cells(panel)
    masks = {k: cells[k] for k in ("all", "v13_C1C2", "c3")}
    choices = true & y["compete"]
    masks.update(
        compete=any_owner(y["compete"]),
        truth_compete=any_owner(choices),
        truth_contact=any_owner(present & true),
        true_uncovered=~any_owner(present & true),
        signal=any_owner(abs(y["site_delta"]) > 1e-7),
    )
    family = panel["merged_family"].to_numpy()
    report = audit.judge.system_grade.intervals(family, masks, rr, CONTRASTS, draws=8192)
    report["binding"] = dict(
        pin=PIN,
        source=digest(__file__),
        ledger=audit.hist.SHA,
        targets=sha(truth),
        grade=digest(audit.judge.system_grade.__file__),
    )
    report["changes"] = {
        k: dict(
            up=int((v > rr["base"]).sum()),
            down=int((v < rr["base"]).sum()),
            first_gain=int(((v == 1) & (rr["base"] < 1)).sum()),
            first_loss=int(((v < 1) & (rr["base"] == 1)).sum()),
        )
        for k, v in rr.items()
    }
    print(report["counts"], report["scores"], report["changes"])
    print({k: v["exact"] for k, v in report["contrasts"].items()})
    return report


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    m.d.io.stamp(m.ROOT / "movement_grade.json", report)
