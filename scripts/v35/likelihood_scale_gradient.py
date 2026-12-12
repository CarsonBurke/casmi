"""Directional derivatives of fixed-slate V34 scores at common ion support."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v34 import nomination, nomination_grid, nomination_model, slate_inputs, slate_physics
from scripts.v35 import likelihood_scale as parts
from scripts.v35 import likelihood_scale_read as inputs
from scripts.v35 import slates
from scripts.v35.likelihood_scale import require

REPORT = "e81bff8164650cb947d1e9bf283d27d43c4b8baedbab2ea05a32c079eea2ce37"
EPS = 0.001


def direction(start, off, obs, pairs, pmz):
    """Prepare the tangent of each log midpoint path on the eligible ions."""
    require(
        pairs.shape == (len(start) - 1, 2)
        and pairs.dtype.kind == "i"
        and start[0] == 0
        and start[-1] == len(off) - 1
        and (pairs[:, 0] != pairs[:, 1]).all()
        and (pairs >= start[:-1, None]).all()
        and (pairs < start[1:, None]).all()
        and pmz.shape == (len(pairs),)
        and np.all(pmz > 0),
        "invalid opponent axis",
    )
    sizes = off[pairs + 1] - off[pairs]
    require(np.array_equal(sizes[:, 0], sizes[:, 1]), "different peak counts")
    row = np.repeat(np.arange(len(sizes)), sizes[:, 0])
    offset = np.arange(len(row)) - (sizes[:, 0].cumsum() - sizes[:, 0])[row]
    ix = off[pairs[row]] + offset[:, None]
    p, w, llr = (obs[ix, j] for j in (4, 7, 2))
    valid = (
        (obs[ix, 0] > 0) & (w > 0) & (p > np.exp(-39.9)) & (p < 0.99998) & (llr > -14.9) & (llr < 24.9)
    ).all(axis=1)
    # Without a second supported ion, shape cannot change at fixed total.
    valid &= np.bincount(row[valid], minlength=len(pairs))[row] >= 2
    ix, row = ix[valid], row[valid]
    p, w, llr = p[valid], w[valid], llr[valid]
    log_range = np.log(pmz[row, None] + 2)
    t = obs[ix, 1]
    require(
        np.allclose(np.logaddexp(0, llr) / log_range, obs[ix, 8], atol=2e-6, rtol=1e-5)
        and np.allclose(1 / (1 + np.exp(-llr)), t, atol=1e-6, rtol=1e-5),
        "physical signal gain differs from archive",
    )
    delta = (np.log(p) - np.log(p[:, ::-1])) * 0.5

    def total(x):
        return np.column_stack([np.bincount(row, v, minlength=len(pairs)) for v in x.T])

    base = total(p)[row]
    tangent = delta - total(p * delta)[row] / base
    stats = dict(
        support=np.bincount(row, minlength=len(pairs)),
        budget=total(w * abs(tangent)).sum(axis=1),
        analytic=parts.difference(total(w * t * tangent)),
    )

    def perturb(step):
        positive = p * np.exp(step * delta)
        altered = positive * (base / total(positive)[row])
        log_step = np.log(altered / p)
        dll = np.log1p(t * np.expm1(log_step))
        # Preserve the stored base error to rounding accuracy; differentiate
        # the unclipped expression before applying its known saturation.
        residual = np.log(w.clip(min=1e-6)) - np.log(altered)
        require(
            (altered < 0.99999).all()
            and (altered > np.exp(-40)).all()
            and np.allclose(total(altered), total(p), rtol=1e-12, atol=1e-14),
            "out of projected probability support",
        )
        return (
            ix,
            {
                1: t * np.exp(log_step - dll),
                2: (llr + log_step).clip(-15, 25),
                3: obs[ix, 3] + dll,
                4: altered,
                5: np.log(altered),
                8: (obs[ix, 8] + dll / log_range).clip(-10, 20),
                9: residual.clip(-10, 10),
            },
            total(w * dll),
        )

    return stats, perturb


def gradients(model, start, off, obs, g, pairs, pmz, eps=EPS):
    """Re-evaluate the complete readout, including its dependence on all rivals."""
    stats, perturb = direction(start, off, obs, pairs, pmz)
    owner = np.repeat(np.arange(len(g)), np.diff(off))
    require(np.array_equal(obs[:, 14:], g[owner, 1::-1]), "different scores before intervention")

    def evaluate(step):
        ix, update, ll = perturb(step)
        changed, raw = obs.copy(), g.copy()
        for j, values in update.items():
            changed[ix, j] = values
        raw[pairs, :2] += ll[..., None]
        changed[:, 14:] = raw[owner, 1::-1]
        design = nomination_model.features(start, off, changed, raw)
        fitted = parts.learned(design, raw[:, 0], model)
        return {k: parts.difference(y[pairs]) for k, y in dict(raw=raw[:, 0], **fitted).items()}

    plus, minus = evaluate(eps), evaluate(-eps)
    out = {k: (plus[k] - minus[k]) / (2 * eps) for k in plus}
    return dict(**stats, **out, error=abs(out["raw"] - stats["analytic"]))


def summarize(block):
    support = block["support"]
    budget = block["budget"].mean()
    require(np.isfinite(budget) and budget > 0, "no directions to study")
    return dict(
        n=len(support),
        eligible=int((support >= 2).sum()),
        budget=float(budget),
        max_error=float(block["error"].max()),
        derivatives={
            k: dict(
                mean=float(x.mean()),
                absolute=float(abs(x).mean()),
                normalized=float(abs(x).mean() / budget),
                q10_50_90=parts.quantiles(x),
                sign_agrees_raw=int((x * block["raw"] > 0).sum()),
            )
            for k, x in block.items()
            if k not in ("support", "budget", "error")
        },
    )


def assess(model, data, pmz):
    start = data["start"]
    off = data["ion_off"]
    use, ranks = parts.opponents(start, data["global"][:, 0])
    pairs = ranks["top"]
    width = np.diff(start)[use]
    sections = np.r_[0, width.cumsum()]
    result = []
    i = 0
    while i < len(use):
        j = max(i + 1, np.searchsorted(sections, sections[i] + 1024, side="right") - 1)
        ids = use[i:j]
        local = sections[i : j + 1] - sections[i]
        shift = start[ids] - local[:-1]
        slots = np.arange(local[-1]) + np.repeat(shift, width[i:j])
        n = off[slots + 1] - off[slots]
        ions = np.r_[0, n.cumsum()]
        index = np.arange(ions[-1]) + np.repeat(off[slots] - ions[:-1], n)
        result.append(
            gradients(
                model,
                local,
                ions,
                data["obs"][index].astype(float),
                data["global"][slots].astype(float),
                pairs[i:j] - shift[:, None],
                pmz[ids],
            )
        )
        i = j
    out = {k: np.concatenate([r[k] for r in result]) for k in result[0]}
    summary = summarize(out)
    require(summary["max_error"] < 1e-4, "raw derivative check failed")
    return summary


def run():
    report = json.loads(checked(inputs.ROOT / "report.json", REPORT).read_bytes())
    model = nomination_model.load(nomination.OUT / "fit.json", inputs.FIT)["complete"]
    train = slate_physics.receipt(nomination_grid.ROOT, inputs.TRAIN)
    ids = nomination.roster()[1]
    mass = np.load(nomination.SPECTRA / "precursor_mz.npy", mmap_mode="r", allow_pickle=False)[ids]
    require(inputs.sha(mass[np.argsort(ids)]) == train["spectra"]["precursor_mz"], "different fit pmz")
    fit = assess(model, nomination_grid.load(inputs.TRAIN), mass.astype(float))
    print("fit", fit, process(), flush=True)
    meta = slate_physics.receipt(slate_inputs.TRANSFER, slate_inputs.TRANSFER_SHA)
    name = "spectra/precursor_mz.npy"
    pmz = np.load(checked(slate_inputs.TRANSFER / name, meta["files"][name]), allow_pickle=False)
    direct = assess(model, slates.transfer(), pmz.astype(float))
    print("direct", direct, process(), flush=True)
    require(
        fit["n"] == report["train"]["top"]["all"]["n"] and direct["n"] == report["direct"]["top"]["all"]["n"],
        "different diagnostic scope",
    )
    return dict(
        train=fit,
        direct=direct,
        epsilon=EPS,
        source=slate_physics.digest(Path(__file__)),
        parent=REPORT,
        allow_promotion=False,
    )


def main():
    path = inputs.ROOT / "gradient.json"
    require(not path.exists(), "already measured")
    with Scope() as scope:
        result = run()
    result.update(scope=scope.report(), usage=process())
    with path.open("x") as fp:
        json.dump(result, fp, allow_nan=False, indent=2)
    print(path, slate_physics.digest(path), result["usage"])


if __name__ == "__main__":
    main()
