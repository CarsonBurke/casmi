"""Apply one frozen noise law to local diagnostics and corrected development nominations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_judge as judge
from scripts.v33 import response_energies_domain_transfer as transfer
from scripts.v34 import slate_inputs, slate_physics
from scripts.v35 import replicate_noise as noise
from scripts.v35 import replicate_noise_fit as fit

FROZEN = "62ce7ff3902ecc2abefe82df1abaec2710845e91afe7cbb1e44bfa63e8ea90ef"
CORRECTED = "38cf4d55239d5543f18601734e0833817b2d0b1ee8c3e1ec95c0d4a8dc3c772f"


def load():
    params = json.loads(fit.data.checked(fit.ROOT / "frozen.json", FROZEN).read_bytes())
    require(
        params["code"] == fit.data.sha(fit.__file__)
        and params["noise"] == fit.data.sha(noise.__file__)
        and params["reducer"] == fit.data.sha(fit.issue_physical.__file__)
        and params["source"] == fit.INTERNAL
        and params["anchor"] == fit.prefit()["fit"]["anchor"]
        and params["allow_promotion"] is False,
        "changed serial calibration",
    )
    return params


def predict(x, params):
    out = {"anchor": x[:, 0]}
    for name, (names, z) in fit.designs(x).items():
        out[name] = fit.model.predict(params["arms"][name], names, z)
    for i, k in enumerate(noise.ARMS):
        out[f"shape_{k}"] = x[:, 1 + i * 3]
    return out


def reliability(score, confidence, orientation):
    require(
        score.shape == confidence.shape == orientation.shape
        and np.isfinite(score).all()
        and ((confidence >= 0) & (confidence <= 1)).all()
        and (abs(orientation) == 1).all(),
        "bad reliability predictions",
    )
    prob = 0.5 * (1 + confidence)
    truth = 0.5 * (1 + np.sign(score * orientation))

    def cell(mask):
        if not mask.any():
            return {"n": 0}
        return dict(
            n=int(mask.sum()),
            predicted=float(prob[mask].mean()),
            observed=float(truth[mask].mean()),
            mse=float(np.mean((truth[mask] - prob[mask]) ** 2)),
        )

    band = np.minimum((5 * confidence).astype(int), 4)
    return dict(
        **cell(np.ones(len(truth), bool)),
        unresolved=int((confidence == 0).sum()),
        bins=[cell(band == k) for k in range(5)],
    )


def compare(pred, component):
    stats = {k: judge.measures(v) for k, v in pred.items()}
    names = ("anchor", "scaled", "flat", "within")
    metrics = ("single", "nll", "both", "exchange")
    diffs = np.column_stack([stats["total"][m] - stats[k][m] for k in names for m in metrics])
    limits = iter(judge.intervals(diffs, component))
    avg = iter(diffs.mean(0))
    return dict(
        scores={k: {m: float(v[m].mean()) for m in metrics} for k, v in stats.items()},
        total_minus={k: {m: [float(next(avg)), *next(limits).tolist()] for m in metrics} for k in names},
    )


def diagnostic(params):
    series, old, new = fit.inputs("held")
    groups, which = fit.select(series, [0])
    near = groups["similarity"].to_numpy() >= 0.5
    require(len(groups) == 3204 and near.sum() == 261, "changed diagnostic support")
    phi, outcomes = fit.recurring(series, old, new, which)
    result = {"moments": noise.report(phi, outcomes, params["variance"])}
    del phi, outcomes
    idx, bounds = fit.rows(series, which)
    anchors = series.selected[idx]
    require(np.all(np.add.reduceat(anchors.astype(int), bounds[:-1]) == 1), "changed anchors")
    x = fit.extract(series, old, new, idx, params["anchor"], params["variance"])
    out = predict(x, params)
    for name, mask in (("near", near), ("all", np.ones(len(groups), bool))):
        pair = groups["component"].to_numpy()[mask]
        one = {k: v[anchors].reshape(-1, 2)[mask] for k, v in out.items()}
        pooled = {
            k: (np.add.reduceat(v, bounds[:-1]) / np.diff(bounds)).reshape(-1, 2)[mask]
            for k, v in out.items()
        }
        single = x[anchors][np.repeat(mask, 2)]
        result[name] = dict(
            pairs=int(mask.sum()),
            single=compare(one, pair),
            pooled=compare(pooled, pair),
            reliability={
                k: reliability(single[:, 1 + i * 3], single[:, 3 + i * 3], np.tile([1, -1], mask.sum()))
                for i, k in enumerate(noise.ARMS)
            },
        )
    return result


def issue(params):
    root = slate_inputs.TRANSFER
    transfer_meta = slate_physics.receipt(root, slate_inputs.TRANSFER_SHA)
    off = slate_physics._arrays(root, transfer_meta, ("off",))["off"]
    meta = slate_physics.receipt(transfer.ROOT, CORRECTED)
    require(
        meta["schema"] == transfer.SCHEMA
        and meta["transfer"] == slate_inputs.TRANSFER_SHA
        and meta["legacy"] == slate_physics.ARCHIVE
        and len(off) == 9213
        and np.sum(np.diff(off) == 0) == 99,
        "changed corrected votes",
    )
    tape = slate_physics._physics(transfer.ROOT, meta)
    pieces = []
    for start in range(0, len(off) - 1, 1536):
        stop = min(len(off) - 1, start + 1536)
        obs = tape["obs"][off[start] : off[stop]]
        g = tape["global"][start:stop]
        offsets = off[start : stop + 1] - off[start]
        x = fit.evidence(obs, g, offsets, params["anchor"], params["variance"])
        swap = fit.evidence(obs[:, ::-1], g[:, ::-1], offsets, params["anchor"], params["variance"])
        swap[:, 3::3] *= -1
        require(np.allclose(x, -swap, atol=1e-11, rtol=0), "graph reversal changed shape confidence")
        pieces.append(x)
    out = predict(np.vstack(pieces), params)
    for v in out.values():
        v[np.diff(off) == 0] = 0
    path = fit.ROOT / "transfer.npz"
    with path.open("xb") as f:
        np.savez(f, **out)
    return fit.data.sha(path)


if __name__ == "__main__":
    with Scope() as scope:
        params = load()
        issued = issue(params)
        result = diagnostic(params)
    result.update(
        transfer=issued,
        source=CORRECTED,
        frozen=FROZEN,
        code=fit.data.sha(Path(__file__)),
        allow_promotion=False,
        usage=process(),
        scope=scope.report(),
    )
    path = fit.ROOT / "report.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        json.dumps(
            dict(
                sha=fit.data.sha(path),
                transfer=issued,
                usage=result["usage"],
                moments=result["moments"],
                primary=result["near"]["single"]["total_minus"]["flat"],
            )
        )
    )
