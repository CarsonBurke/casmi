"""Decompose a fixed one-sided accuracy change into reciprocal exchange transitions.

The two spectra are combined exclusively for retrospective judgment.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_fit as fit
from scripts.v33 import physical_correction_judge as judge

HELD_SHA = "031a36f63b8c9b9393a4b51006739646b47e348b239b98b15c6700be066a7417"
TAPE = fit.ROOT / "margins.npz"
DETAIL = fit.ROOT / "response.json"


def decompose(raw, corrected):
    """Rows = raw states, columns = corrected states. Each row of scores is (s,t)."""

    def split(scores):
        require(scores.ndim == 2 and scores.shape[1] == 2 and np.isfinite(scores).all(), "wrong pair margins")
        s, t = scores.T
        response = s - t
        offset = np.abs(s + t)
        mass = np.abs(response) + offset
        relative = np.divide(offset, mass, out=np.zeros_like(mass, dtype=float), where=mass > 0)
        state = np.select([(s > 0) & (t < 0), (s < 0) & (t > 0), (s != 0) & (t != 0)], [0, 2, 1], default=3)
        return state, response > 0, relative, mass > 0

    require(raw.shape == corrected.shape, "misaligned arms")
    a, ok0, r0, live0 = split(raw)
    b, ok1, r1, live1 = split(corrected)
    net = 2 * (judge.measures(corrected)["single"] - judge.measures(raw)["single"])

    def table(x, y, n, weight=None):
        return np.bincount(x * n + y, weights=weight, minlength=n * n).reshape(n, n).tolist()

    live = live0 & live1
    result = {
        "pairs": len(a),
        "states": ["both_right", "same_choice", "both_wrong", "ties"],
        "transitions": table(a, b, 4),
        "exchange_order": ["incorrect_or_tied", "correct"],
        "exchange": table(ok0, ok1, 2),
        "net_directions": table(ok0, ok1, 2, net),
    }
    for name, active in (("nonzero", live), ("both_exchange", live & ok0 & ok1)):
        if active.any():
            result[name] = dict(
                n=int(active.sum()),
                raw_offset_share=float(r0[active].mean()),
                corrected_offset_share=float(r1[active].mean()),
                smaller=int((r1[active] < r0[active]).sum()),
            )
    return result


def replay():
    from casmi.cache import release_random
    from casmi.molstore import MolStore, mol_cache
    from scripts.v33.ion_direction_read import strata

    require(not DETAIL.exists() and not TAPE.exists(), "replay already archived")
    ref = json.loads(checked(judge.REPORT, HELD_SHA).read_bytes())
    model = json.loads(checked(fit.MODEL, judge.MODEL_SHA).read_bytes())
    require(
        model["bindings"] == fit.bindings() and ref["model_sha"] == judge.MODEL_SHA, "wrong source binding"
    )
    pairs, obs, g, off = fit.read()
    p, scans = fit.split(pairs, True)
    names, x, counts, swaps = fit.extract(obs, g, off, scans)
    scores = {k: v.reshape(-1, 2) for k, v in judge.scores_and_removals(model, names, x).items()}
    masks = strata(p, MolStore(mol_cache()))
    release_random()
    masks.update(
        near_weak=masks["near"] & (counts["weak"].reshape(-1, 4).sum(1) > 0),
        near_no_positive=masks["near"] & (counts["positive"].reshape(-1, 4).sum(1) == 0),
    )
    require(set(masks) == set(ref["cells"]), "wrong held groups")
    transitions = {}
    checks = 0
    for k, mask in masks.items():
        for arm, y in scores.items():
            for key, v in judge.measures(y[mask]).items():
                expected = ref["cells"][k]["scores"][arm][key]
                require(abs(float(v.mean()) - expected) < 1e-12, f"score changed at {k}/{arm}/{key}")
                checks += 1
        transitions[k] = decompose(scores["raw"][mask], scores["conditional"][mask])
    with TAPE.open("xb") as f:
        np.savez(f, **scores)
    return dict(
        bindings=model["bindings"],
        judge=fit.digest(Path(judge.__file__)),
        model_sha=judge.MODEL_SHA,
        report=HELD_SHA,
        tape=fit.digest(TAPE),
        checks=checks,
        swaps=swaps,
        order="pairs.parquet local fold 0, X-minus-Y on s then t",
        transitions=transitions,
    )


if __name__ == "__main__":
    with Scope() as scope:
        report = replay()
    report.update(usage=process(), scope=scope.report())
    with DETAIL.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("transitions", "bindings")}))
