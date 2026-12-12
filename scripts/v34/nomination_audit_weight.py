"""Post hoc negative control for the repeated measurement weights of each physical choice."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.v34 import nomination_audit as audit
from scripts.v34 import nomination_audit_replay as replay

PROOF = "84c6c3b6c1b89ba96895564323440ea0bd2849495abe7ee9b07adf2aed0f6667"


def weight_counts(start, off, weights):
    """Exact equality without hashing or source information, plus one common vector per scan."""
    size = np.diff(start)
    n = np.diff(off)
    require(
        start[0] == off[0] == 0
        and len(n) == start[-1]
        and off[-1] == len(weights)
        and np.all(size >= 2)
        and np.all(n >= 0)
        and np.isfinite(weights).all()
        and np.array_equal(n, np.repeat(n[start[:-1]], size)),
        "incompatible measurements",
    )
    count = np.empty(start[-1], np.int64)
    canonical = np.empty_like(weights)
    for a, b in zip(start[:-1], start[1:], strict=True):
        segment = slice(off[a], off[b])
        x = weights[segment].reshape(b - a, -1)
        common = x.mean(0, dtype=np.float64)
        canonical[segment].reshape(b - a, -1)[:] = common
        if x.shape[1] == 0:
            count[a:b] = b - a
        else:
            v = np.ascontiguousarray(x).view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).ravel()
            _, index, freq = np.unique(v, return_inverse=True, return_counts=True)
            count[a:b] = freq[index]
    return count, canonical


def summarize(delta, component):
    require(len(delta) == len(component) and np.isfinite(delta).all(), "invalid contrast")
    _, g = np.unique(component, return_inverse=True)
    effect = float(delta.mean())
    residual = np.bincount(g, weights=delta - effect)
    n = len(residual)
    require(n > 1, "single component")
    se = float(np.sqrt(n / (n - 1) * np.sum(residual**2)) / len(delta))
    return dict(delta=effect, cluster_se=se, normal95=[effect - 1.96 * se, effect + 1.96 * se])


def measure(p, data):
    start = data["start"]
    count, canonical = weight_counts(start, data["ion_off"], data["obs"][:, 7])
    size = np.diff(start)
    target = data["candidate"] == np.repeat(np.arange(len(size)), size)
    group = np.repeat(p["component"].to_numpy(), 2)
    multi = size >= 4
    a = replay.payoffs(start, target, count.astype(float))[multi]
    b = replay.payoffs(start, target, np.zeros(len(count)))[multi]
    out = {}
    for j, name in enumerate(("rr", "top1")):
        out[name] = dict(
            uniform=float(b[:, j].mean()),
            mode=float(a[:, j].mean()),
            **summarize(a[:, j] - b[:, j], group[multi]),
        )
    return out, target, canonical


def intervention(data, target, canonical, model, predict):
    """Same held inputs and readout, changing only the direct per-candidate weight feature."""
    start = data["start"]

    def apply():
        return predict(model, start, data["ion_off"], data["obs"], data["global"])

    before = apply()
    data["obs"][:, 7] = canonical
    after = apply()
    owner = np.repeat(np.arange(len(start) - 1), np.diff(start))
    report = {}
    for name in replay.ARMS:
        a, b = before[name], after[name]

        def winner(s):
            return s == np.maximum.reduceat(s, start[:-1])[owner]

        changed = np.logical_or.reduceat(winner(a) != winner(b), start[:-1])
        credits = [replay.payoffs(start, target, v)[:, 0] for v in (a, b)]
        report[name] = dict(
            max_score_change=float(np.max(abs(a - b))),
            rr_changes=int(np.count_nonzero(credits[0] != credits[1])),
            winner_changes=int(changed.sum()),
        )
    return report


def main():
    from scripts.v34 import nomination, nomination_grid, nomination_hold_grid, nomination_model

    path = audit.ROOT / "weights.json"
    require(not path.exists(), "already issued")
    with usage.Scope() as scope:
        proof = json.loads(checked(audit.ROOT / "replay.json", PROOF).read_bytes())
        require(proof["issue"] == replay.SEALED and proof["grids"] == replay.GRIDS, "wrong tapes")
        issue = json.loads(
            checked(nomination_hold_grid.held.ROOT / "issued.json", replay.SEALED).read_bytes()
        )
        params = nomination_model.load(nomination.OUT / "fit.json", issue["fit"])
        results = {}
        for role in ("fit", "held"):
            if role == "fit":
                p, _, _ = nomination.roster()
                data = nomination_grid.load(replay.GRIDS[role])
            else:
                p, data = nomination_hold_grid.load(replay.GRIDS[role])
            results[role], target, canonical = measure(p, data)
            if role == "held":
                results["intervention"] = intervention(
                    data, target, canonical, params, nomination_model.predict
                )
            del data
    results.update(
        replay=PROOF,
        process=usage.process(),
        scope=scope.report(),
        source=receipt.file_digest(Path(__file__)),
    )
    receipt.write(path, results)
    print(receipt.file_digest(path), results)


if __name__ == "__main__":
    main()
