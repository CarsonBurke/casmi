"""Split the archived uniform shared contribution into dilution, recentering and tail."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import response_coverage_attribution as attr

OUTPUT = attr.cf.coverage.ROOT / "normalization.json"
ATTR = "6179be665666915135db5fe203f5edf165a9e48f32f48b922d21c70d982d9920"


def split(model, obs, g, bounds, code):
    """All rows are eligible. Use the original denominator definition including usable unmatched peaks."""
    require((code <= 1).all(), "unexpected unfiltered rows")
    original = code == 0
    base_bounds = np.r_[0, np.cumsum(original)][bounds]
    names, old, counts = attr.pc.features(obs[original], g, base_bounds)
    _, full, expanded = attr.pc.features(obs, g, bounds)
    keep = np.array(
        [
            attr.category(k) == "shared.uniform.conditional"
            for k in np.asarray(names)[attr.pc.arm_indices(names, "conditional")]
        ]
    )

    def contribution(x):
        return attr.terms(model, names, x)[:, keep].sum(1)

    n = expanded["selected"][:, 1].clip(min=1.0)
    diluted = old * np.sqrt(counts["selected"][:, 1].clip(min=1.0) / n)[:, None]
    recentered = diluted.copy()
    scan = np.repeat(np.arange(len(g)), np.diff(bounds))

    def total(x):
        return np.bincount(scan, weights=x, minlength=len(g))

    # Only these two shared coordinates depend nonlinearly on other peaks.
    w = obs[:, :, 7].astype(float).mean(1)
    shared = ((obs[:, :, 0] > 0) & (obs[:, :, 6] == 0)).all(1) & (w > 0)
    res = obs[:, :, 9].astype(float)
    weight = shared * obs[:, :, 1].astype(float).min(1) * np.sqrt(w)
    shift = total(weight * res.mean(1).clip(-5, 5)) / (0.25 + total(weight))
    corrected = res - shift[scan, None]
    for k, val in (("centered_abs", abs(corrected)), ("centered_shape", np.tanh(corrected / 2))):
        j = names.index("conditional.shared." + k)
        effect = shared * (val[:, 0] - val[:, 1]) / np.sqrt(n[scan])
        require(np.allclose(total(effect), full[:, j], atol=1e-12, rtol=1e-12), "centering mismatch")
        recentered[:, j] = total(effect * original)
    values = np.column_stack([contribution(x) for x in (old, diluted, recentered, full)])
    return np.diff(values, axis=1)


def explain():
    require(not OUTPUT.exists(), "normalization issued")
    prior = json.loads(checked(attr.OUTPUT, ATTR).read_bytes())
    report = json.loads(checked(attr.grade.REPORT, attr.REPORT_SHA).read_bytes())
    model = json.loads(checked(attr.cf.MODEL, report["model"]).read_bytes())
    ext = model["bindings"]["extension"]
    require(model["bindings"] == attr.cf.bindings(ext), "source drift")
    pairs, data = attr.cf.read(ext)
    p, ids = attr.fit.split(pairs, True)
    near = p["similarity"].to_numpy() >= 0.5
    obs, g, bounds, code = data.take(ids[np.repeat(near, 2)])
    allowed = code <= 1
    delta = split(
        attr.cf.baseline_model(), obs[allowed], g, np.r_[0, np.cumsum(allowed)][bounds], code[allowed]
    )
    sign = np.tile([1.0, -1.0], int(near.sum()))
    result = {}
    with np.load(checked(attr.grade.MARGINS, report["tape"]), allow_pickle=False) as tape:
        for arm in ("eligible", "uncapped"):
            flip = (np.sign(tape[arm][near]) - np.sign(tape["base"][near])).ravel() * sign
            row = {}
            for name, mask in (("damage", flip < 0), ("rescue", flip > 0), ("stable", flip == 0)):
                avg = (delta[mask] * sign[mask, None]).mean(0)
                ref = prior["close"][arm][name]["shift"]["uncap"]["shared.uniform.conditional"]
                require(abs(avg.sum() - ref) < 1e-12, "total change inconsistent")
                row[name] = dict(n=int(mask.sum()), denominator=avg[0], center=avg[1], tail=avg[2], total=ref)
            result[arm] = row
    return dict(attr=ATTR, script=attr.fit.digest(Path(__file__)), result=result)


if __name__ == "__main__":
    with Scope() as scope:
        out = explain()
    out.update(usage=process(), scope=scope.report())
    with OUTPUT.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(sha=attr.fit.digest(OUTPUT), **out)))
