"""Activation-level diagnosis on the signed internal 36715 study. Run under cpujob."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from casmi.v34 import response
from scripts.v33 import response_judge as judge
from scripts.v33 import response_judge_forward as control
from scripts.v34 import activations as probes
from scripts.v34 import fit_response as fit

OUT = Path("data/tmp/v34_activations_20261211/report.json")
BLOCK = 128


def load():
    meta = json.loads(checked(fit.OUTPUT / "receipt.json", control.FIT).read_bytes())
    require(
        meta["input_sha256"] == fit.INPUT_SHA == judge.PROJECTION
        and meta["roster_sha256"] == fit.ROSTER_SHA
        and meta["arms"]["full"]["parameters"] == 91844,
        "different response study",
    )
    sources = {Path(k).name: v for k, v in meta["code"].items()}
    for src in (fit, response):
        path = Path(src.__file__)
        checked(path, sources[path.name])
    payload = torch.load(
        checked(fit.OUTPUT / "full.pt", meta["files"]["full.pt"]), map_location="cpu", weights_only=True
    )
    base, bm = fit.read_projection(fit.BASE, fit.INPUT_SHA, ("x", "off", "q"))
    physical, pm = fit.read_projection(fit.PHYSICS, meta["physics_sha256"], ("obs", "global"))
    edit, em = fit.read_projection(fit.EDIT, meta["edit_sha256"], ("obs",))
    require(
        bm["pairs"] == pm["pairs"] == em["pairs"] == judge.PAIRS
        and pm["response"] == em["parent"] == fit.INPUT_SHA
        and pm["inputs"]["checkpoint"] == control.FOLDA
        and pm["global_channels"][:2] == ["ll_fwd", "ll_obs"]
        and [pm["obs_channels"][i] for i in (4, 5, 9, 14, 15)]
        == ["p_pred", "log_p_pred", "intensity_residual", "ll_obs", "ll_fwd"]
        and payload["channels"] == ["paths", "physics", "edit"]
        and payload["layers"] == 2,
        "input order or upstream changed",
    )
    pairs = pl.read_parquet(checked(fit.PAIRS, judge.PAIRS))
    held = pairs["fold"].to_numpy() == 0
    near = pairs["similarity"].to_numpy() >= 0.5
    require(
        (len(pairs), int(held.sum()), int((near & ~held).sum()), int((near & held).sum()))
        == (16850, 3204, 1199, 261)
        and fit.holdout_roster(pairs.filter(held)) == fit.ROSTER_SHA
        and pairs.group_by("component").agg(pl.col("fold").n_unique())["fold"].max() == 1,
        "wrong roles",
    )
    fit.active_rows(base["off"], ~held)
    raw = control.raw_margins(physical["global"], np.ones(len(pairs), bool))["ll_fwd"]
    reader = response.ResponseReader(126).eval()
    reader.load_state_dict(payload["model"], strict=True)
    obs = dict(paths=base["x"], physics=physical["obs"], edit=edit["obs"])
    blocks = [(torch.from_numpy(a), *payload["normalization"][name]) for name, a in obs.items()]
    return reader, torch.from_numpy(base["off"]), torch.from_numpy(base["q"]), blocks, held, near, raw


def prepare(blocks, offsets, query, first, stop):
    lo, hi = int(offsets[2 * first]), int(offsets[2 * stop])
    z = torch.cat([fit.standardize(x[lo:hi], mean, scale).bfloat16() for x, mean, scale in blocks], dim=2)
    ids = torch.arange(2 * (stop - first))
    index, mask = fit.positions(offsets[2 * first : 2 * stop + 1] - lo, ids)
    return z[index].float(), query[lo:hi].bfloat16()[index].float(), mask


@torch.inference_mode()
def run_all():
    reader, off, query, blocks, held, near, raw = load()
    variants = probes.interventions(reader)
    n = len(held)
    h = np.empty((n, 2, 64), dtype=np.float32)
    scores = {k: np.full((n, 2), np.nan) for k in ("cpu", "neutral", *variants)}
    scores["folda"] = raw
    energies = {k: {} for k in ("fit", "held")}
    max_err = 0.0
    print("loaded", process(), flush=True)
    for first in range(0, n, BLOCK):
        stop = min(first + BLOCK, n)
        sl = slice(first, stop)
        x, q, valid = prepare(blocks, off, query, first, stop)
        margin, z, neutral, err = probes.trace(reader, x, q, valid)
        max_err = max(err, max_err)
        scores["cpu"][sl] = margin.view(-1, 2).numpy()
        scores["neutral"][sl] = neutral.view(-1, 2).numpy()
        h[sl] = z.view(-1, 2, 64).numpy()
        if first == 0:
            # Reorder independent measurements and reverse both candidates.
            order = torch.arange(0, len(x), 3).flip(0)
            torch.testing.assert_close(
                -reader(x[order].flip(2), q[order], valid[order]).margin, margin[order], rtol=1e-5, atol=1e-5
            )
        if not near[sl].any():
            continue
        locations = np.flatnonzero(near[sl]) + first
        keep = torch.from_numpy(np.repeat(near[sl], 2))
        xn, qn, vn = x[keep], q[keep], valid[keep]
        for name, model in variants.items():
            scores[name][locations] = model(xn, qn, vn).margin.view(-1, 2).numpy()
        for k, test in (("fit", False), ("held", True)):
            idx = torch.from_numpy(np.repeat(held[locations] == test, 2))
            if idx.any():
                for name, value in probes.energies(reader, xn[idx], vn[idx]).items():
                    energies[k][name] = energies[k].get(name, 0.0) + value
        if first % (32 * BLOCK) == 0:
            print("pairs", stop, process(), flush=True)
    require(max_err < 1e-4 and np.isfinite(h).all(), "hidden score mismatch")
    for values in energies.values():
        norm = values["total"]
        for k in values:
            values[k] /= norm
    w = reader.read[-1].weight[0].numpy().astype(float)
    heads, geometry = probes.project(h[(~held) & near], w)
    for name, weight in heads.items():
        scores[name] = h @ weight
    require(all(np.isfinite(a[near]).all() for a in scores.values()), "nonfinite close score")
    print("intervened", max_err, process(), flush=True)
    return (
        scores,
        held,
        near,
        dict(
            hidden_max_error=max_err,
            early_relative_energy=energies,
            projections=geometry,
            weights={name: value.tolist() for name, value in heads.items()},
        ),
    )


def read(x):
    m = judge.measures(x)
    return {
        **{k: m[k] for k in ("single", "both", "exchange", "abs_intercept", "response", "ties")},
        "repeated": (x[:, 0] * x[:, 1] > 0).astype(float),
        "abs_response": np.abs(m["response"]),
        "common_sq": m["intercept"] ** 2,
        "response_sq": m["response"] ** 2,
    }


def report_group(values):
    baseline = values["cpu"]
    rows = {}
    for name, x in values.items():
        if not np.isfinite(x).all():
            continue
        metrics = read(x)
        row = {k: float(v.mean()) for k, v in metrics.items()}
        row["rms_ratio"] = float(np.sqrt(row.pop("common_sq") / max(1e-20, row.pop("response_sq"))))
        for label in ("folda", "cpu"):
            reference = values[label]
            wins = x * np.array([1.0, -1.0]) > 0
            before = reference * np.array([1.0, -1.0]) > 0
            prev_response = reference[:, 0] > reference[:, 1]
            same_exchange = prev_response == (x[:, 0] > x[:, 1])
            row["vs_" + label] = dict(
                rescued=int((wins & ~before).sum()),
                damaged=int((~wins & before).sum()),
                gained_exchange=int((~prev_response & (x[:, 0] > x[:, 1])).sum()),
                lost_exchange=int((prev_response & (x[:, 0] <= x[:, 1])).sum()),
                both_to_repeat=int((before.all(1) & (x[:, 0] * x[:, 1] > 0)).sum()),
                repeat_to_both=int((wins.all(1) & (reference[:, 0] * reference[:, 1] > 0)).sum()),
                lost_with_exchange_still_right=int(
                    ((~wins & before) & (same_exchange & prev_response)[:, None]).sum()
                ),
            )
        common = x.mean(1)
        contribution = (baseline - x).mean(1)
        row["common_removed_rms"] = float(np.sqrt(np.mean(contribution**2)))
        row["common_remaining_rms"] = float(np.sqrt(np.mean(common**2)))
        rows[name] = row
    return rows


def contrast(values, component):
    pairs = [("smooth", "cpu"), ("smooth", "folda"), ("cpu", "folda")]
    extra = [(k, "cpu") for k in values if k not in ("cpu", "smooth", "folda", "offset_only", "issued")]
    pairs += extra
    metrics = ("single", "both", "exchange", "repeated")
    measures = {k: np.column_stack([read(x)[m] for m in metrics]) for k, x in values.items()}
    ids, counts = judge.component_draws(component, 4096)
    by_group = np.zeros((counts.shape[1], len(pairs), len(metrics)))
    np.add.at(by_group, ids, np.stack([measures[x] - measures[y] for x, y in pairs], axis=1))
    samples = counts @ by_group.reshape(len(by_group), -1)
    samples = samples.reshape(-1, len(pairs), len(metrics)) / (counts @ np.bincount(ids))[:, None, None]
    means = by_group.sum(axis=0) / len(component)
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        f"{x}-{y}": {m: [float(a[i, j]) for a in (means, lo, hi)] for j, m in enumerate(metrics)}
        for i, (x, y) in enumerate(pairs)
    }


def evaluate():
    scores, held, near, details = run_all()
    tape, groups, masks, _, signatures = control.load()
    np.testing.assert_array_equal(near[held], masks["near"])
    np.testing.assert_array_equal(scores["folda"][held], tape["ll_fwd"])
    issued = np.full_like(scores["cpu"], np.nan)
    issued[held] = tape["full"]
    scores["issued"] = issued
    checks = {}
    for name in ("near", "all"):
        mask = masks[name]
        x = scores["cpu"][held][mask]
        t = tape["full"][mask]
        diff = np.abs(x - t)
        checks[name] = dict(
            sign_changes=int((np.sign(x) != np.sign(t)).sum()),
            n=int(x.size),
            max_abs=float(diff.max()),
            mean_abs=float(diff.mean()),
        )
        require(checks[name]["sign_changes"] <= 0.01 * x.size, "CPU replay changed too many signs")
    result = dict(checks=checks, signatures=signatures, details=details, groups={})
    for key, mask in (("fit_near", ~held & near), ("fit", ~held)):
        result["groups"][key] = report_group({k: v[mask] for k, v in scores.items()})
    for key in ("all", "near", "one_end", "equal_one_cut", "other_near"):
        mask = masks[key]
        values = {k: v[held][mask] for k, v in scores.items()}
        result["groups"][key] = report_group(values)
        if key == "near":
            result["comparisons"] = contrast(values, groups[mask])
    result["sources"] = {path.name: fit.digest(path) for path in map(Path, (__file__, probes.__file__))}
    return result


if __name__ == "__main__":
    require(not OUT.exists(), "already issued")
    torch.set_num_threads(grant())
    with Scope() as scope:
        output = evaluate()
    output.update(scope=scope.report(), usage=process())
    blob = json.dumps(output, allow_nan=False, indent=2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x") as file:
        file.write(blob)
    print(fit.digest(OUT), output["checks"], output["usage"], output["scope"])
