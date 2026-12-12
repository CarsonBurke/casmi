"""Check whether the archived hybrid channel does more than shift generated odds."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import Scope, process
from scripts.v34 import prior_limits as base
from scripts.v34 import prior_limits_upstream as up
from scripts.v34 import slate_prior as prior

OUTPUT = base.OUTPUT.parent / "channels.json"


def offsets(owner, generated, hybrid):
    """Recover an owner-level log shift from raw score rows, verifying constancy."""
    require(
        owner.ndim == 1
        and owner.shape == generated.shape == hybrid.shape
        and generated.dtype == bool
        and np.isfinite(hybrid).all(),
        "bad channel axes",
    )
    route = 2 * owner + generated
    count = int(owner.max() + 1)
    n = 2 * count
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, route, hybrid)
    np.maximum.at(hi, route, hybrid)
    present = np.isfinite(lo)
    require(present[1::2].any() and present.reshape(-1, 2).any(1).all(), "empty channel")
    spread = float(np.max(hi[present] - lo[present]))
    mid = np.zeros(n)
    mid[present] = 0.5 * (lo[present] + hi[present])
    use = present[1::2]
    anchor = mid[::2]
    shift = mid[1::2] - anchor
    h = shift[use]
    stats = dict(
        max_spread=spread,
        generated_owners=int(use.sum()),
        both_owners=int((use & present[::2]).sum()),
        mean=float(h.mean()),
        sd=float(h.std()),
        range=[float(min(0, h.min())), float(max(0, h.max()))],
        quantiles=np.quantile(h, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
    )
    return anchor[owner], shift[owner] * generated, stats


def constant_law(search, parts):
    owner = np.repeat(np.arange(len(search.owner_start) - 1), np.diff(search.raw_start[search.owner_start]))
    generated = parts["generated"]
    anchor, shift, stats = offsets(owner, generated, parts["H"])
    if stats["max_spread"] >= 1.0e-10:
        return None, {}, stats
    clean = parts["L"] + parts["c1"] + (parts["C"] + parts["G"]) + anchor
    lo, hi = stats["range"]
    center = (lo + hi) / 2
    constant = replace(
        search,
        score=clean + center * generated,
        catalogue=(hi - lo) * 0.5 * generated,
        likelihood=np.zeros_like(clean),
    )
    constant.validate()
    return constant, dict(midpoint=clean + shift, uniform=clean + stats["mean"] * generated), stats


def analyze():
    data = prior.load(base.PRIOR)
    search, controls, parts = up.raw_inputs(data)
    active = np.arange(len(search.start) - 1)
    variable = replace(search, catalogue=parts["G"], likelihood=parts["H"])
    variable.validate()
    constant, keys, stats = constant_law(search, parts)
    print(stats, flush=True)
    keys.update(
        baseline=controls["baseline"],
        without_H=controls["no_channel"],
        without_G=controls["no_generated"],
        without_GH=parts["L"] + parts["c1"] + parts["C"],
    )
    tape = {k: search.issue(active, raw=x)[2][0] for k, x in keys.items()}
    if constant is not None:
        tape["center"] = constant.issue(active)[2][0]
    for i, suffix in enumerate(("_library", "")):
        np.testing.assert_allclose(tape["baseline"][i], data["direct" + suffix], rtol=0, atol=1e-11)
    from scripts.v34.slate_judge_reference import reference

    c = reference()
    meta = json.loads(checked(prior.ROOT / "receipt.json", base.PRIOR).read_bytes())
    require(c.slots == meta["slots"] and np.array_equal(c.owner, data["owner"]), "slot mismatch")
    groups, weights, _ = base.groups(c, meta)
    outcome = {
        k: np.array([np.nan_to_num(grouped_rr(c.start, c.truth, x)) for x in scores])
        for k, scores in tape.items()
    }
    measurements = {}
    for p, packet in enumerate(up.PACKETS):
        obs = {k: x[p] for k, x in outcome.items()}
        cells = dict(v13_C1C2=c.cells["v13_C1C2"], c3=c.cells["c3"], v13_C3=c.cells["c3"])
        contrasts = paired(
            c.family, cells, obs, [(k, "baseline") for k in obs if k != "baseline"], draws=4096
        )
        measurements[packet] = dict(
            scores={k: dict(zip(groups, (x @ weights).tolist(), strict=True)) for k, x in obs.items()},
            contrasts={k: v["exact"] for k, v in contrasts["contrasts"].items()},
            changed={k: int((x != obs["baseline"]).sum()) for k, x in obs.items()},
        )
    bounds = {}
    if constant is not None:
        bounds["constant"] = up.optimize(
            constant, c.truth, c.weight, (1, 0), outcome["center"] @ c.weight, budget=1500, min_width=1.0e-9
        )
    bounds["joint"] = up.optimize(
        variable, c.truth, c.weight, (1, 1), outcome["baseline"] @ c.weight, budget=1500, min_width=1.0e-9
    )
    print(bounds, flush=True)
    return dict(
        oracle_only=True,
        allow_promotion=False,
        prior=base.PRIOR,
        source=prior.sha(Path(__file__).read_bytes()),
        upstream=prior.sha(Path(up.__file__).read_bytes()),
        packets=up.PACKETS,
        offsets=stats,
        intervals=bounds,
        measured=measurements,
    )


def main():
    require(not OUTPUT.exists(), "already graded")
    with Scope() as scope:
        result = analyze()
    result.update(usage=process(), scope=scope.report())
    with OUTPUT.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(OUTPUT, prior.sha(OUTPUT.read_bytes()), result["usage"])


if __name__ == "__main__":
    main()
