"""Read prediction-only Direct support for the likelihood hiding assay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.posterior import prepare
from scripts.v34 import slate_drawings, slate_inputs, slate_physics_domains, slate_prior
from scripts.v34 import slate_judge_tapes as tapes
from scripts.v34.slate_prior_inputs import PRIMARY
from scripts.v35 import likelihood_proxy as lp
from scripts.v35.likelihood_proxy import require

ROOT = Path("data/tmp/v35_likelihood_proxy_20261211")
V8 = "1c7360eca1a6c0db0ae500b242fa8564628a556a504a33f6b132afccadbb6ecd"
PHYSICS = "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f"
AUDIT = "9bc6b6707842c29894b10699f8c2f0df3322116d9d00956c2ea51bfa7c492804"
MODEL = "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35"


def physical(meta, d):
    directory, sha = tapes.FROZEN["model_domains"]
    require(sha == MODEL and np.all(np.diff(d["slot_off"]) > 0), "changed acquisition support")
    header, issued = tapes.read_scores(
        directory / "receipt.json", MODEL, meta["slots"], np.diff(d["slot_off"]) > 0
    )
    require(header["physics"] == PHYSICS, "changed Forward")
    tapes._model(d, header, issued["raw"], corrected=True)
    path = slate_physics_domains.ROOT
    receipt = json.loads(checked(path / "receipt.json", PHYSICS).read_bytes())
    require(
        receipt["global_channels"] == ["ll_fwd", "ll_obs", "unmatched_mass", "smooth_log_m"],
        "changed physical axes",
    )
    scores = np.load(checked(path / "global.npy", receipt["files"]["global.npy"]), allow_pickle=False)
    scans = scores[d["slot_instance"], 0].astype(float)
    starts = d["slot_off"][:-1]
    sums, maxima = np.add.reduceat(scans, starts), np.maximum.reduceat(scans, starts)
    means = [slate_inputs.aggregate(d, a)[0] for a in scores.T[1:]]
    return np.column_stack([issued[k] for k in lp.PHYSICAL[:3]] + means + [sums, maxima])


def targets(rows, prior):
    """Engine, Part-5 and v8 use the winning raw key before metric-key collapse."""
    key = ["uid", "metric_key"]
    tmp = Path("data/tmp")
    primary = pl.read_parquet(checked(tmp / PRIMARY, slate_prior.PRIMARY), columns=[*key, "ll_E", "ll_E_raw"])
    fwd_key = ["mol_id", "metric_key"]
    fwd = pl.read_parquet(
        checked(tmp / prepare.RUN / f"fwd_v8_3dom_{prepare.TEST}.parquet", V8),
        columns=[*fwd_key, "ll_fwd_sum", "ll_fwd_nom"],
    ).unique(fwd_key, keep="first", maintain_order=True)
    frame = (
        rows.select(*key, "log_L_E")
        .with_columns(mol_id=pl.col("uid").str.split(":").list.get(1).cast(pl.Int64))
        .join(primary, on=key, how="left", maintain_order="left", validate="m:1")
        .join(fwd, on=fwd_key, how="left", maintain_order="left", validate="m:1")
    )
    known = prior["channel"] != 2
    values = frame.select(*lp.TARGETS).to_numpy()
    require(np.all(np.isfinite(values) == known[:, None]), "unexpected engine support")
    require(np.array_equal(values[known, 0], prior["ll_E"][known]), "changed likelihood")
    require(np.array_equal(values[known, 1], frame["ll_E_raw"].to_numpy()[known]), "changed raw E")
    return values, {k: frame[k].to_numpy() for k in ("ll_fwd_sum", "ll_fwd_nom")}


def inputs():
    meta, d = tapes.projection(tapes.PROJECTION)
    receipt = slate_prior.receipt(tapes.PRIOR)
    # The prior also contains decision scores. Project only the six necessary fields.
    fields = ["start", "owner", "generated", "formula_id", "channel", "ll_E"]
    with np.load(checked(slate_prior.ROOT / "prior.npz", receipt["predictions"]), allow_pickle=False) as z:
        p = {k: z[k] for k in fields}
    for key in fields:
        require(slate_prior.array_sha(p[key]) == receipt["arrays"][key], "prior axis changed")
        if key in d:
            require(np.array_equal(d[key], p[key]), "projection order changed")
    rows, aliased, _, obs = slate_drawings.source()
    checked(Path("data/tmp/v34_slate_drawings_20261211/report.json"), AUDIT)
    require(meta["slots"] == receipt["slots"] == obs["slots"].item(), "wrong slot order")
    require(rows["physical"].equals(rows["inverse"]), "different selected literal")
    known, shared = p["channel"] != 2, p["channel"] == 1
    require(
        np.array_equal(rows["search"].is_not_null().to_numpy(), known)
        and np.array_equal(rows["written"].is_not_null().to_numpy(), p["channel"] != 0)
        and np.array_equal(rows["is_c3"].fill_null(1).cast(pl.Boolean).to_numpy(), p["generated"]),
        "wrong proposal origin",
    )
    same = (rows["search"] == rows["written"]).fill_null(False).to_numpy()
    require(same.sum() == 1229 and shared.sum() == 3105, "writer and search overlap changed")
    inv = obs["direct"].astype(float)
    np.testing.assert_allclose(inv[known, 0], rows["s_ret"].to_numpy()[known], rtol=0, atol=3e-5)
    x = np.column_stack([physical(meta, d), inv])
    y, fwd = targets(rows, p)
    masks = dict(
        generated=p["generated"],
        catalogue=~p["generated"],
        literal=same,
        alternate_spelling=shared & ~same,
        shared_generated=shared & p["generated"],
        shared_catalogue=shared & ~p["generated"],
        changed_key=(rows["metric_key"] != rows["mk"]).fill_null(False).to_numpy(),
        multiple_raw=np.isin(rows["slot"].to_numpy(), aliased["slot"].to_numpy()),
        single_scan=np.diff(d["slot_off"]) == 1,
        multiple_scans=np.diff(d["slot_off"]) > 1,
    )
    return p, x, y, fwd, rows["mk"].to_numpy(), masks, meta["slots"]


def forward_check(p, x, fwd, masks):
    """Uncalibrated analogous Forward sums. Separate numerical drift from failed support."""
    owner, start = p["owner"], p["start"]
    pred = x[:, lp.PHYSICAL.index("sum")]
    out = {}
    for name, y in fwd.items():
        known = (p["channel"] != 2) & np.isfinite(y)
        count = np.add.reduceat(known.astype(int), start)
        require(count.min() > 0, "owner without measured Forward summary")
        split = np.where(known, np.arange(len(y)), -1)
        pair = lp.pairs(owner, p["formula_id"], known, split)
        ref = np.add.reduceat(np.where(known, y, 0), start) / count
        diff = np.abs(pred[known] - y[known])
        selected = dict(all=known, shared=known & (p["channel"] == 1))
        selected.update({k: v & known for k, v in masks.items()})
        out[name] = dict(
            unmeasured=int(((p["channel"] != 2) & ~known).sum()),
            exact=int((diff == 0).sum()),
            close_001=int((diff <= 0.01).sum()),
            max_abs=float(diff.max()),
            read=lp.compare(owner, y, ref[owner], pred, pair, selected),
        )
    return out


def assay(p, x, y, split, masks, *, primary):
    owner, known = p["owner"], p["channel"] != 2
    predictions = lp.hide(owner, x, y, known, split)
    hidden = split >= 0
    scope = {"all": hidden, **{k: hidden & v for k, v in masks.items()}}
    if not primary:
        for name in ("catalogue", "generated"):
            scope[name + "_exclusive"] = masks[name] & (p["channel"] == 0)
    pair = lp.pairs(owner, p["formula_id"], known, split)
    result = {}
    for j, target in enumerate(lp.TARGETS):
        result[target] = {}
        for name, values in predictions.items():
            read = lp.compare(
                owner,
                y[:, j],
                predictions["mean"][:, j],
                values[:, j],
                pair,
                scope,
                bootstrap=primary and name in ("physical", "adapted"),
            )
            read["top"] = lp.top(owner, known, split, y[:, j], values[:, j])
            result[target][name] = read
    return result


def observed_range(owner, known, values):
    """Rate of extrapolation beyond the owner's observed range on the actual missing slots."""
    start = np.r_[0, 1 + np.flatnonzero(np.diff(owner))]
    lo = np.minimum.reduceat(np.where(known[:, None], values, np.inf), start, axis=0)[owner]
    hi = np.maximum.reduceat(np.where(known[:, None], values, -np.inf), start, axis=0)[owner]
    return dict(
        below=(values < lo)[~known].mean(axis=0).tolist(), above=(values > hi)[~known].mean(axis=0).tolist()
    )


def run():
    p, x, y, fwd, keys, masks, slots = inputs()
    owner, channel = p["owner"], p["channel"]
    known = channel != 2
    counts = np.add.reduceat((channel == 0).astype(int), p["start"])
    summary = dict(
        schema="casmi.v35.likelihood-proxy.v1",
        allow_promotion=False,
        slots=slots,
        inputs=dict(
            projection=tapes.PROJECTION,
            prior=tapes.PRIOR,
            model=MODEL,
            physics=PHYSICS,
            drawings=AUDIT,
            v8=V8,
            inverse=slate_prior.OBSERVATIONS,
            part5=slate_prior.PRIMARY,
        ),
        code={f.name: file_digest(f) for f in (Path(__file__), Path(lp.__file__))},
        channels=np.bincount(channel).tolist(),
        owners=len(p["start"]),
        exclusive_anchors=[int(counts.min()), int(counts.max())],
        features=lp.FEATURES,
        targets=lp.TARGETS,
        forward=forward_check(p, x, fwd, masks),
        shared=assay(p, x, y, np.where(channel == 1, 0, -1), masks, primary=True),
        cross=assay(p, x, y, lp.shards(owner, known, keys), masks, primary=False),
    )
    predictions, fitted = lp.predict(owner, x, y, known)
    out = {"slot": np.flatnonzero(~known)}
    summary["coefficients"] = fitted
    support = {"features": observed_range(owner, known, x)}
    for name, values in predictions.items():
        out[name] = values[~known]
        support[name] = observed_range(owner, known, np.where(known[:, None], y, values))
    summary["extrapolation"] = support
    return summary, out


def main():
    require(not ROOT.exists(), "existing proxy study")
    with Scope() as scope:
        report, out = run()
    report.update(usage=process(), scope=scope.report())
    ROOT.mkdir()
    with (ROOT / "writer.npz").open("xb") as stream:
        np.savez(stream, **out)
    report["writer"] = file_digest(ROOT / "writer.npz")
    with (ROOT / "report.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False, sort_keys=True)
    print(file_digest(ROOT / "report.json"), report["usage"], report["channels"])
    for target, scores in report["shared"].items():
        for name, read in scores.items():
            print(target, name, read["all"], read["top"])


if __name__ == "__main__":
    main()
