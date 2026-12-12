"""Prove the published V35 Direct scores from fitted weights, without answers or a grade.

The publisher accepts four arrays. Its SHA commits to those bytes but alone
cannot show that the declared model computed them. Rebuild the models,
gather equal-width buckets independently and reconstruct every signed logit.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.usage import Scope, process
from casmi.v34 import receipt
from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v34 import slate_physics as tape
from scripts.v34.slate_physics import require
from scripts.v35 import features, provenance, slates, train

FIT = "a30278f8992c03fef54916429c0b1e9ef65429a1f2a12831f57ef0829bda6631"
WEIGHTS = "cd980dbf83ffdf885806ae99a6a5695d241bce0f6db56a52c0578aab8614a6d0"
GRID = "016779078d797e14abd91d26dd9d70cf68aa8566daa7fcdb818a59ec3cf74e4a"
PHYSICS = "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f"
MODEL = "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35"
ISSUE = "b4e813c1627ce01a9b71286c8d6d6de9ebab659226d4aeded6220c419683e9b1"
SCORER = "7b2159344ecbd4a5e8b7da24af4ffa9fca171d9373366835a1c3d23a64d3ed60"
TOL = 1.0e-11


def _load_models():
    fit = slates.fit_receipt(FIT)
    require(
        fit["grid_sha"] == GRID == provenance.FIT
        and fit["weights"] == WEIGHTS
        and fit["trainer"] == train.sha(train.__file__)
        and fit["inputs"] == train.sha(Path(__file__).with_name("choices.py"))
        and fit["sources"] == train.sources()
        and fit["uniform"] is True
        and fit["epochs"] == train.EPOCHS == 10
        and (fit["scans"], fit["slots"], fit["ions"]) == (27292, 139808, 6403104),
        "invalid fitted lineage",
    )
    training = tape.receipt(provenance.ROOT / "fit", GRID)
    measurement = tape.receipt(slates.domains.ROOT, PHYSICS)
    require(
        training["role"] == "fit"
        and training["schema"] == provenance.SCHEMA
        and training["parent"] == provenance.HISTORICAL["fit"]
        and training["graph_first"] is measurement["graph_first"] is True
        and training["allow_promotion"] is measurement["allow_promotion"] is False
        and training["forward"] == measurement["forward"] == receipt.FORWARD
        and training["training"] == measurement["training"] == receipt.FIT_PHYSICS
        and training["global_channels"] == measurement["global_channels"] == list(tape.GLOBAL)
        and training["obs_channels"] == measurement["obs_channels"] == list(tape.OBS)
        and all(
            training["sources"][k] == measurement["sources"][k]
            for k in ("kernel", "extractor", "load", "export", "merge")
        ),
        "different acquisition extractor",
    )
    raw = receipt.authenticated(slates.FIT / "weights.pt", WEIGHTS)
    weights = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    require(tuple(weights) == ARMS == slates.ARMS, "changed model roster")
    models = {}
    for key, state in weights.items():
        model = PeakCompetition(key)
        require(
            all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in state.values()),
            "invalid weights",
        )
        model.load_state_dict(state, strict=True)
        models[key] = model.double().eval()
    return models


def _published():
    meta = tape.receipt(slates.ROOT, ISSUE)
    projected = tape.receipt(slates.grid.ROOT, slates.PROJECTION)
    require(
        meta["schema"] == slates.SCHEMA
        and meta["projection"] == slates.PROJECTION
        and meta["model"] == MODEL == slates.MODEL
        and meta["physics"] == PHYSICS == slates.PHYSICS
        and meta["forward"] == receipt.FORWARD
        and meta["fit"] == FIT
        and meta["fit_role"] == "fit"
        and meta["weights"] == WEIGHTS
        and meta["slots"] == projected["slots"]
        and meta["direction"] == "higher"
        and meta["allow_promotion"] is False
        and meta["code"] == train.sha(slates.__file__)
        and train.sha(Path(__file__).with_name("issue.py")) == SCORER
        and (meta["scans"], meta["instances"], meta["peaks"], meta["scored"], meta["empty"])
        == (2053, 84107, 3245385, 34615, 0),
        "changed issue lineage",
    )
    raw = receipt.authenticated(slates.ROOT / "scores.npz", meta["predictions"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
        require(payload.files == meta["arms"] == list(ARMS), "incomplete publication")
        issued = dict(payload)
    path = slates.grid.ROOT / "start.npy"
    start = np.load(
        io.BytesIO(receipt.authenticated(path, projected["files"]["start.npy"])), allow_pickle=False
    )
    require(len(start) == 845, "wrong owner roster")
    return issued, np.r_[start, meta["scored"]]


def compare(x, y, offsets, *, on_change=None):
    """Compare *exact* ordinal partitions, including ties, as well as absolute numeric error."""
    require(
        x.dtype == y.dtype == np.float64
        and x.shape == y.shape
        and x.ndim == 1
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "invalid score vector",
    )
    require(
        offsets.dtype == np.int64
        and offsets.ndim == 1
        and len(offsets) > 1
        and offsets[0] == 0
        and offsets[-1] == len(x)
        and (np.diff(offsets) > 0).all(),
        "incomplete score axis",
    )
    owner = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    order = np.lexsort((x, owner))
    left, right = order[:-1], order[1:]
    same = owner[left] == owner[right]
    ties = x[left] == x[right]
    changed = same & ((ties != (y[left] == y[right])) | (~ties & (y[left] > y[right])))
    if on_change is not None:
        for a, b in zip(left[changed], right[changed], strict=True):
            on_change(a, b)
    error = np.abs(x - y)
    scale = np.spacing(np.maximum(np.abs(x), 1).astype(np.float32))
    return dict(
        max_abs=float(error.max()),
        max_fp32_steps=float(np.max(error / scale)),
        changed_groups=int(len(np.unique(owner[left[changed]]))),
        adjacent_ties=int((same & ties).sum()),
        broken_ties=int((changed & ties).sum()),
        new_ties=int((changed & ~ties & (y[left] == y[right])).sum()),
        strict_reversals=int((changed & ~ties & (y[left] > y[right])).sum()),
        max_changed_gap=float(
            np.maximum(
                np.abs(x[left[changed]] - x[right[changed]]), np.abs(y[left[changed]] - y[right[changed]])
            ).max(initial=0)
        ),
    )


def menu(reference, actual, offsets, *, on_change=None):
    require(tuple(reference) == tuple(actual) == ARMS, "wrong arm order")
    return {k: compare(reference[k], actual[k], offsets, on_change=on_change) for k in ARMS}


def passed(results):
    return tuple(results) == ARMS and not any(
        d["changed_groups"] or d["max_abs"] > TOL for d in results.values()
    )


def physical(data):
    """Inspect the source before preprocessing can clamp invalid evidence or replace NaNs."""
    require(set(data) == {"start", "ion_off", "global", "obs"}, "unexpected evidence source")
    start, off, g, x = (data[k] for k in ("start", "ion_off", "global", "obs"))
    require(
        start.dtype == off.dtype == np.int64
        and start.ndim == off.ndim == 1
        and len(start) > 1
        and len(off) > 1
        and start[0] == off[0] == 0
        and start[-1] == len(off) - 1
        and g.shape == (start[-1], 4)
        and x.shape == (off[-1], 16)
        and x.dtype == g.dtype == np.float32
        and np.isfinite(g).all(),
        "wrong evidence layout",
    )
    n, p = np.diff(start), np.diff(off)
    require(
        ((n >= 1) & (n <= 42)).all()
        and ((p >= 0) & (p <= 48)).all()
        and np.array_equal(np.repeat(p[start[:-1]], n), p),
        "wrong observed ion axis",
    )
    max_spread = 0.0
    rounded = 0
    for lo, hi in zip(start[:-1], start[1:], strict=True):
        obs = x[off[lo] : off[hi]].reshape(hi - lo, p[lo], 16)
        if not obs.size:
            continue
        matched, pred, missing, w = (obs[..., j] for j in (0, 4, 6, 7))
        require(
            np.isfinite(obs).all()
            and np.all((matched == 1) | (matched == 0))
            and np.all((pred >= 0) & (pred <= 1))
            and np.array_equal(missing, pred == 0)
            and np.all(obs[..., 5][pred == 0] == 0)
            and np.all(obs[..., -2:] == g[lo:hi, None, 1::-1])
            and np.all(w >= 0),
            "invalid physical evidence",
        )
        spread = np.ptp(w, axis=0)
        require(np.all(spread <= 1e-6 + 1e-5 * w.min(axis=0)), "candidate-specific measured weight")
        max_spread = max(max_spread, float(spread.max()))
        rounded += int(np.count_nonzero(spread))
    return dict(
        max_measurement_spread=max_spread, rounded_ions=rounded, empty_scans=int((p[start[:-1]] == 0).sum())
    )


def _buckets(data):
    """No padded candidates, separate equal-width scans, descend by peak count within each width."""
    start, off = data["start"], data["ion_off"]
    width = np.diff(start)
    counts = np.diff(off)[start[:-1]]
    for k in np.unique(width):
        ids = np.flatnonzero(width == k)
        ids = ids[np.argsort(-counts[ids], kind="stable")]
        batch = train.BUDGET // k
        for at in range(0, len(ids), batch):
            block = ids[at : at + batch]
            slots = start[block, None] + np.arange(k)
            ions = np.arange(max(1, counts[block[0]]))
            peaks = off[slots, None] + ions
            np.copyto(peaks, -1, where=ions >= counts[block, None, None])
            yield slots, peaks


@torch.inference_mode()
def replay(data, models, *, normalizer=features.normalize, alternate=None):
    """Double precision on CPU after the same float32 physical normalization as fitting."""
    proof = physical(data)
    require(tuple(models) == ARMS, "missing networks")
    n = len(data["global"])
    ordinary, reverse = ({a: np.full(n, np.nan) for a in ARMS} for _ in range(2))
    alternative = {a: np.full(n, np.nan) for a in ARMS} if alternate else None
    visits = np.zeros(n, np.int32)
    obs = data["obs"] if len(data["obs"]) else np.zeros((1, 16), np.float32)
    for slots, peaks in _buckets(data):
        np.add.at(visits, slots, 1)
        valid = torch.ones(slots.shape, dtype=torch.bool)
        x = torch.from_numpy(obs[np.maximum(peaks, 0)])
        g = torch.from_numpy(data["global"][slots])
        live = torch.from_numpy(peaks >= 0)
        calls = [(False, ordinary, normalizer), (True, reverse, normalizer)]
        if alternate:
            calls.append((False, alternative, alternate))
        for reversed_, dest, normalize in calls:
            inputs = (x.flip(1), g.flip(1), valid, live.flip(1)) if reversed_ else (x, g, valid, live)
            normalized = normalize(*inputs)
            args = tuple(v.double() for v in normalized)
            rows = slots[:, ::-1] if reversed_ else slots
            require(torch.equal(args[1][..., 0], inputs[1][..., 0].double()), "raw likelihood changed")
            for name, network in models.items():
                dest[name][rows] = network(*args, valid).numpy()
    require(np.all(visits == 1), "missing or repeated acquisition slot")
    changed = set()
    proof["permutation"] = menu(ordinary, reverse, data["start"], on_change=lambda a, b: changed.add((a, b)))
    off = data["ion_off"]
    proof["changed_pairs"] = len(changed)
    proof["identical_inputs"] = sum(
        np.array_equal(data["global"][a], data["global"][b])
        and np.array_equal(data["obs"][off[a] : off[a + 1]], data["obs"][off[b] : off[b + 1]])
        for a, b in changed
    )
    return ordinary, reverse, alternative, proof


def reduce_slots(scores, off, instance):
    """Scatter scan scores to keys independently from the publisher's reduceat in Direct order."""
    lengths = np.diff(off)
    require(
        off[0] == 0
        and (lengths > 0).all()
        and off[-1] == len(instance)
        and np.array_equal(np.sort(instance), np.arange(len(instance))),
        "invalid acquisition map",
    )
    owners = np.empty(len(instance), np.int64)
    owners[instance] = np.repeat(np.arange(len(lengths)), lengths)
    return {k: np.bincount(owners, weights=v) / lengths for k, v in scores.items()}


def changed_pairs(x, y):
    """All altered comparisons, including ties hidden by other adjacent changes."""
    i, j = np.triu_indices(len(x), 1)
    sign = np.sign(x[i] - x[j])
    alt = np.sign(y[i] - y[j])
    return i[sign != alt], j[sign != alt]


def _source_diff(data, off, instance, left, right):
    """Check whether every raw observed and global row is identical, acquisition by acquisition."""
    ion = data["ion_off"]
    channels = np.zeros(20)
    for a, b in zip(instance[off[left] : off[left + 1]], instance[off[right] : off[right + 1]], strict=True):
        u = data["obs"][ion[a] : ion[a + 1]]
        v = data["obs"][ion[b] : ion[b + 1]]
        require(u.shape == v.shape, "changed acquisition layout")
        delta = np.r_[
            np.max(np.abs(u - v), axis=0, initial=0.0), np.abs(data["global"][a] - data["global"][b])
        ]
        channels = np.maximum(channels, delta)
    return channels


def impact(data, off, instance, reference, actual, control):
    """Bounds after scoring only. No ancestry flags or priors ever reach neural inputs."""
    from scripts.v34.slate_contract_bound import MAX_WEIGHT, worst_case

    start, formula, prior, strict = control
    bounds = dict.fromkeys(("all", "formula", "strict", "strict_formula"), 0.0)
    owners = pairs = winner = top25 = boundary = identical = 0
    channels = np.zeros(20)
    for lo, hi in zip(start[:-1], start[1:], strict=True):
        x, y = reference[lo:hi], actual[lo:hi]
        # The sorted pair gives a complete certificate when every adjacent order agrees.
        order = np.argsort(x)
        if np.array_equal(np.sign(np.diff(x[order])), np.sign(np.diff(y[order]))):
            continue
        owners += 1
        left, right = changed_pairs(x, y)
        pairs += len(left)
        winner += int(not np.array_equal(x == x.max(), y == y.max()))
        k = min(25, len(x))
        original = x >= np.partition(x, -k)[-k]
        current = y >= np.partition(y, -k)[-k]
        boundary += int(not np.array_equal(original, current))
        high = original | current
        top25 += int((high[left] | high[right]).any())
        for a, b in zip(left, right, strict=True):
            delta = _source_diff(data, off, instance, lo + a, lo + b)
            identical += int(not delta.any())
            channels = np.maximum(channels, delta)
        for key in bounds:
            active = strict[lo:hi] if key.startswith("strict") else np.ones(len(x), bool)
            groups = formula[lo:hi] if key.endswith("formula") else None
            bounds[key] += MAX_WEIGHT * worst_case(prior[lo:hi], active, x, y, groups)
    return dict(
        owners=owners,
        pairs=pairs,
        identical_pairs=identical,
        winner_set=winner,
        any_top25_order=top25,
        top25_set=boundary,
        rr_bounds=bounds,
        source_differences={
            k: float(v)
            for k, v in zip((*tape.OBS, "g_fwd", "g_obs", "g_unmatched", "g_smooth"), channels, strict=True)
            if v
        },
    )


def _control(start):
    from scripts.v34 import slate_contract_audit, slate_contract_exposure

    data, prior = slate_contract_audit._inputs()
    require(np.array_equal(data["start"], start[:-1]), "changed prior axis")
    _, strict = slate_contract_exposure.strict_masks(data)
    return start, data["formula_id"], prior["direct"], strict


def _at_risk(signed, start, delta=2e-6):
    return np.array(
        [
            any(np.any(np.diff(np.sort(v[a:b])) <= delta) for v in signed.values())
            for a, b in zip(start[:-1], start[1:], strict=True)
        ]
    )


def _subset(data, off, instance, control, signed):
    start, formula, prior, strict = control
    use = _at_risk(signed, start)
    slots = np.repeat(use, np.diff(start))
    votes = np.repeat(slots, np.diff(off))
    active = np.zeros(len(instance), bool)
    active[instance] = votes
    scans = np.logical_or.reduceat(active, data["start"][:-1])
    widths = np.diff(data["start"])
    require(np.array_equal(np.repeat(scans, widths), active), "partial acquisition")
    lengths = np.diff(data["ion_off"])
    d = {
        "start": np.r_[0, widths[scans].cumsum()],
        "global": data["global"][active],
        "ion_off": np.r_[0, lengths[active].cumsum()],
        "obs": data["obs"][np.repeat(active, lengths)],
    }
    filtered = np.r_[0, np.diff(start)[use].cumsum()]
    scores = {k: v[slots] for k, v in signed.items()}
    return (
        d,
        np.r_[0, np.diff(off)[slots].cumsum()],
        active.cumsum()[instance[votes]] - 1,
        (filtered, formula[slots], prior[slots], strict[slots]),
        scores,
    )


def envelope(x, base, active, formula=None):
    """Worst possible loss and gain at one owner under any 1e-6 perturbation per logit."""
    from casmi.metric import expected_rr, place
    from scripts.v34.slate_contract_bound import _destinations

    above, tied = place(base[None, :], base[:, None])
    rr = expected_rr(above.sum(1), tied.sum(1) - 1)
    selected = np.flatnonzero(active)
    groups = (
        [selected]
        if formula is None
        else [selected[formula[selected] == k] for k in np.unique(formula[selected])]
    )
    loss = gain = 0.0
    for pos in groups:
        if len(pos) < 2 or (np.diff(np.sort(x[pos])) > 2e-6).all():
            continue
        low, high = _destinations(base, pos, x, rr)
        reward = rr[pos[np.argsort(-base[pos])]]
        delta = x[pos, None] - x[pos][None, :]
        first = (delta < -2e-6).sum(1)
        last = (delta <= 2e-6).sum(1)
        for i in np.flatnonzero(last - first > 1):
            possible = reward[first[i] : last[i]]
            loss = max(loss, high[i] - possible.min())
            gain = max(gain, possible.max() - low[i])
    return loss, gain


def bounds(signed, control, limit=5):
    from scripts.v34.slate_contract_bound import MAX_WEIGHT

    start, formula, prior, strict = control
    output = {}
    for key in ("all", "formula", "strict", "strict_formula"):
        all_bounds = []
        for scores in signed.values():
            values = []
            for a, b in zip(start[:-1], start[1:], strict=True):
                use = strict[a:b] if key.startswith("strict") else np.ones(b - a, bool)
                values.append(
                    envelope(scores[a:b], prior[a:b], use, formula[a:b] if key.endswith("formula") else None)
                )
            all_bounds.append(np.sort(values, axis=0)[-limit:].sum(0))
        loss, gain = np.max(all_bounds, axis=0) * MAX_WEIGHT
        output[key] = [-loss, gain]
    return output


def audit():
    models = _load_models()
    signed, start = _published()
    data = slates.transfer()
    off, instance, _ = slates.assignment()
    data, off, instance, control, signed = _subset(data, off, instance, _control(start), signed)
    start = control[0]
    direct, reverse, ordinary, result = replay(
        data, models, normalizer=rounded_inputs, alternate=features.normalize
    )
    impact_report = {}
    for name, values in (("cpu", ordinary), ("rounded", direct), ("reversed_rounded", reverse)):
        scores = reduce_slots(values, off, instance)
        result[name] = menu(signed, scores, start)
        result[name + "_matched_sum"] = menu(signed, slates.means(values, off, instance), start)
        impact_report[name] = {
            arm: impact(data, off, instance, signed[arm], scores[arm], control) for arm in ARMS
        }
    exact = {k: passed(v) for k, v in result.items() if isinstance(v, dict)}
    return dict(
        issue=ISSUE,
        fit=FIT,
        fitted_grid=GRID,
        transfer=PHYSICS,
        scorer=SCORER,
        proof=result,
        exact=exact,
        impact=impact_report,
        owners=len(start) - 1,
        scans=len(data["start"]) - 1,
        scope="Only published margins <=2e-6 and their full owners. Exhaustive for ordinary CPU order risk in 37303.",
        ordinary_cpu_envelope=bounds(signed, control),
        allow_promotion=False,
    )


def reciprocal_inputs(obs, g, valid, live):
    """Float32 multiplication by the reciprocal for scalar denominators, with the same clipping."""
    x, y, w = features.normalize(obs, g, valid, live)
    x[..., 2] = (obs[..., 2] * (1.0 / 6)).clamp(-4, 4)
    x[..., 3] = (obs[..., 3] * (1.0 / 10)).clamp(-4, 4)
    x[..., 5] = (obs[..., 5] * (1.0 / 10)).clamp(-4, 0)
    x[..., 9] = (obs[..., 9].clamp(-10, 10) * (1.0 / 3)).masked_fill(x[..., 6] == 0, 0.0)
    x[..., 14] = x[..., 9].abs()
    x.masked_fill_(~(live & valid[..., None])[..., None], 0.0)
    y[..., 1] = (g[..., 1] * (1.0 / 10)).clamp(-4, 4)
    y[..., 3] = (g[..., 3] * (1.0 / 5)).clamp(-4, 0)
    y.masked_fill_(~valid[..., None], 0.0)
    return x, y, w


def rounded_inputs(obs, g, valid, live):
    """Float32 reciprocal multiplication plus a single correctly rounded square root."""
    x, y, w = reciprocal_inputs(obs, g, valid, live)
    x[..., 4] = obs[..., 4].clamp(0, 1).double().sqrt().float()
    x[..., 7] = w.double().sqrt().float().unsqueeze(1)
    x.masked_fill_(~(live & valid[..., None])[..., None], 0.0)
    return x, y, w


def probe_inputs():
    """Synthetic channel checks only. No model or measurement files."""
    rng = np.random.default_rng(53)
    x = rng.random((13, 5, 48, 16), dtype=np.float32)
    g = rng.standard_normal((13, 5, 4), dtype=np.float32)
    g[..., :2] *= 7
    g[..., 2] = np.abs(g[..., 2]).clip(0, 1)
    g[..., 3] = -np.abs(g[..., 3])
    x[..., 0] = 1
    x[..., 2] = rng.uniform(-15, 25, x.shape[:3])
    x[..., 3] = rng.uniform(-12, 12, x.shape[:3])
    x[..., 4] = np.exp(-25 * x[..., 4])
    x[..., 5] = np.log(x[..., 4])
    x[..., 6] = 0
    x[..., 7] = x[:, :1, :, 7] / 48
    x[..., 9] = (np.log(x[..., 7].clip(min=1e-6)) - x[..., 5]).clip(-10, 10)
    x[..., 13] *= 4
    x[..., 14:] = g[:, :, None, 1::-1]
    return tuple(map(torch.from_numpy, (x, g, np.ones(x.shape[:2], bool), np.ones(x.shape[:3], bool))))


@torch.inference_mode()
def probe():
    args = probe_inputs()
    cuda = features.normalize(*(v.cuda() for v in args))
    for name, fn in (
        ("ordinary", features.normalize),
        ("reciprocal", reciprocal_inputs),
        ("rounded", rounded_inputs),
    ):
        for c, a, b in zip(("x", "g", "w"), fn(*args), cuda, strict=True):
            delta = (a - b.cpu()).abs()
            counts = (delta != 0).sum(tuple(range(delta.ndim - 1))) if c != "w" else (delta != 0).sum()
            print(name, c, counts.tolist(), float(delta.max()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--cuda-fixture", action="store_true", help="compare float32 kernels on synthetic tensors only"
    )
    if cli.parse_args().cuda_fixture:
        probe()
        return
    torch.set_num_threads(grant())
    with Scope() as scope:
        result = audit()
    result.update(usage=process(), scope=scope.report())
    print(json.dumps(result, allow_nan=False), flush=True)
    if not all(result["exact"].values()):
        raise SystemExit("Strict signed-order check failed")


if __name__ == "__main__":
    main()
