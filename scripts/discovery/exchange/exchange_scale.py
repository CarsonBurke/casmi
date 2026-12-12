"""Separate logit norms from query directions in the signed feature diagnostic."""

import numpy as np

from casmi import usage
from scripts.discovery import catalogue_replay, exchange_roster
from scripts.discovery import exchange_read as read
from scripts.discovery import inverse_writer as receipts
from scripts.discovery import round_grade as lab
from scripts.discovery.frontier_real import require

GRADE = "c30d231439d757269ba76d3d13371d7c8649d0681d240c4eb1456c698d44084f"


def dissect(x, base, bits, rows, cols):
    """Symmetric two-factor attribution of BCE change for each held pair."""

    def norm(z):
        v = np.linalg.norm(z, axis=1, keepdims=True)
        require((v > 0).all() and np.isfinite(v).all(), "no query direction")
        return v

    a, b = norm(base), norm(x)

    def loss(z):
        return read.feature_metrics(z, bits, rows, cols)["bce"]

    before, after = loss(base), loss(x)
    scale_only, direction_only = loss(base * (b / a)), loss(x * (a / b))
    scale = 0.5 * ((scale_only - before) + (after - direction_only))
    angle = 0.5 * ((direction_only - before) + (after - scale_only))
    require(np.allclose(scale + angle, after - before, rtol=0, atol=1e-10), "decomposition drift")
    return dict(
        raw=after,
        norm=b[rows, 0].mean(1),
        scale=scale,
        direction=angle,
        common_norm=loss(x * (40 / b)),
    )


def run():
    signed = read.rotation_grade_issue.read_receipt
    grade = signed(read.ROOT / "grade.json", GRADE)
    report = signed(read.ROOT / "read.json", grade["projection"])
    path = read.ROOT / "read.npz"
    require(
        report["binding"] == read.binding(report["binding"]["fit"]) == grade["binding"]
        and report["payload"] == receipts.digest(path)
        and grade["allow_promotion"] is False,
        "changed readout",
    )
    owners, drawings = read.axes()
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    _, groups, pairs, subsets, _ = lab.reciprocal_indices(c)
    target = exchange_roster.axes(c, pairs)
    require(np.array_equal(owners, target[0]) and np.array_equal(drawings, target[1]), "axes")
    rows, cols = np.searchsorted(owners, c.bank.owners[pairs]), np.searchsorted(drawings, c.answers[pairs])
    bits = np.unpackbits(c.bank.bits[drawings], axis=1, bitorder="big")
    with np.load(path, allow_pickle=False) as source:
        base = source["rot_pair_evidence"].astype(float)
        values = [
            dissect(
                base if key == "rot_pair" else source[f"{key}_evidence"].astype(float), base, bits, rows, cols
            )
            for key in read.ARMS
        ]
    for name, keep in subsets.items():
        cluster = lab.exchange.component_labels(groups[keep])
        results = {k: np.column_stack([v[k][keep] for v in values]) for k in values[0]}
        summary = read.challenge_grade.summarize(read.ARMS, cluster, results)
        for arm, metrics in summary["scores"].items():
            require(abs(grade["cells"][name]["scores"][arm]["bce"] - metrics["raw"]) < 1e-10, "BCE drift")
            print(name, arm, metrics)
        for key, estimates in summary["matched"].items():
            print(name, key, {k: [v["delta"], *v["simultaneous95"]] for k, v in estimates.items()})


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
