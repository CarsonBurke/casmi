"""Probe frozen learned mass mixtures on authenticated reached TRAIN placements.

Assignment and source controls are diagnostic strata. No owner, target or
instrument identifiers enter the precision network. Only aggregate support
and relative conditional densities are published.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import ion_hazard, residual_background, residual_density, yield_reader
from scripts.discovery import (
    analog_memory_inputs,
    event_fit,
    fit_routes_table,
    fit_routes_target,
    fit_routes_two,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import residual_background_fit as trial
from scripts.discovery.refit_model_data import require

PIN = "088cbd3f9428179545f5caf197394633fd177bc9442f981a6256ed81da0d7fe5"
OUT = Path("data/tmp/discovery_residual_mixture_20261212")
N = 4096


@njit(cache=True, nogil=True)
def _signatures(slots, first, second):
    """At most one signed pair per peak. Distinguish ambiguity and clipping."""
    out = np.zeros((len(slots), 96, 4), np.int16)
    for i, q in enumerate(slots):
        if q < 0:
            continue
        for depth in range(2):
            off, hits = first if depth == 0 else second
            for j in range(off[q], off[q + 1]):
                h = hits[j]
                row = out[i, h[0]]
                a = np.int16(h[4] + 256 * h[5])
                b = np.int16(h[6] + 256 * h[7])
                row[3] |= 1 << depth
                if a == -32768 or a == 32767 or b == -32768 or b == 32767:
                    row[0] = 3
                elif row[0] == 0:
                    row[0], row[1], row[2] = 1, a, b
                elif row[0] == 1 and (row[1] != a or row[2] != b):
                    row[0] = 2
    return out


def slots(v, labels, prior):
    """True and strongest distinct same-inventory prior rival, on virtual slots."""
    start, _, back = fit_routes_table.addresses(v)
    width = back.shape[1]
    q = np.flatnonzero(labels.target < width)
    hit = labels.target[q].astype(np.int32)
    require(
        v.role == "fit"
        and labels.sha256 == trial.raw.TARGET
        and v.menu == labels.menu
        and prior.shape == back.shape
        and len(labels.target) == len(back)
        and (back[q, hit] >= 0).all(),
        "different placement or owner",
    )
    rival = np.empty(len(q), np.int32)
    for i in range(0, len(q), 4096):
        sl = slice(i, i + 4096)
        row = q[sl]
        values = prior[row]
        values[v.source.groups[row] != v.source.groups[row, hit[sl], None]] = -np.inf
        values[np.arange(len(row)), hit[sl]] = -np.inf
        found = values.argmax(1)
        rival[sl] = np.where(np.isfinite(values[np.arange(len(row)), found]), found, -1)
    positions = width * start[q]
    own = positions + back[q, hit]
    other = np.where(rival >= 0, positions + back[q, rival.clip(min=0)], -1)
    require(np.all((other < 0) | (other != own)), "rival duplicates answer")
    return q, own, other


def sources(v, q):
    frame = analog_memory_inputs.metadata("fit")
    owners, starts = np.unique(frame["mol_id"].to_numpy(), return_index=True)
    require(np.array_equal(owners, v.source.owners), "inconsistent source owners")
    parent = frame["precursor_mz"].to_numpy().astype(np.float32)
    tims = (frame["lib"] == "enveda-180").to_numpy()
    result = np.zeros((len(q), 96), bool)
    for i in range(0, len(q), 4096):
        sl = slice(i, i + 4096)
        observed = v.source.values[q[sl]]
        live = observed[:, :, 0] > 0
        addresses = starts[q[sl], None] + observed[:, :, 5].astype(np.int32)
        require(np.array_equal(parent[addresses[live]], observed[:, :, 2][live]), "wrong scan order")
        result[sl] = tims[addresses] & live
    return result


def accepted(a, b, common):
    hit = a[:, :, 0] > 0
    unique = a[:, :, 0] == 1
    shared = hit & common & (b[:, :, 0] > 0)
    pair = unique & common & (b[:, :, 0] == 1)
    same = pair & (a[:, :, 1] == b[:, :, 1]) & (a[:, :, 2] == b[:, :, 2])
    return dict(
        covered=hit,
        unique=unique,
        ambiguous=a[:, :, 0] == 2,
        censored=a[:, :, 0] == 3,
        k1=(a[:, :, 3] & 1) > 0,
        k2_only=a[:, :, 3] == 2,
        comparable=common,
        shared=shared,
        unique_shared=pair,
        same_mass=same,
        different_mass=pair & ~same,
        missed=common & ~hit & (b[:, :, 0] > 0),
        distinct_support=common & hit & (b[:, :, 0] == 0),
    )


def census(x, tims, nominal, a, b, common):
    """Count the deployment anchors and condition later diagnostics on declared support."""
    power = x[:, :, 3]
    mz = x[:, :, 0]
    parent = x[:, :, 2]
    masks = accepted(a, b, common)
    result = {}
    live = mz > 0
    focus = live & nominal & (mz >= 0.10 * parent) & (mz <= 0.80 * parent)
    heavy = focus & (power >= 0.01)
    for domain, eligible in (("tims", tims), ("other", ~tims)):
        for sign, pol in (("positive", 1), ("negative", -1)):
            valid = eligible & (x[:, :, 7] == pol)
            for level, scope in (("anchor", live), ("core", focus), ("strong", heavy)):
                key = f"{domain}_{sign}_{level}"
                mask = valid & scope
                covered = mask & masks["covered"]
                counts = {k: int(np.count_nonzero(mask & z)) for k, z in masks.items()}
                counts.update(
                    owners=int(mask.any(1).sum()),
                    anchors=int(mask.sum()),
                    power=float(power.sum(where=mask, dtype=np.float64)),
                    covered_power=float(power.sum(where=covered, dtype=np.float64)),
                )
                result[key] = counts
    return result


def shifted(x, d, e):
    """Centered density basis for no shift, 1.75ppm and specified additive shifts.

    The admission set stays fixed. Both predicted centers move in the
    instrument's frame before conditioning on the observed parent error.
    """
    mz, parent = x[:, 0, None], x[:, 2, None]
    pos = x[:, 7, None] > 0
    u = torch.cat((torch.zeros_like(mz), 0.175 * mz, torch.where(pos, 57.0, 8.0)), 1)
    v = torch.cat((torch.zeros_like(parent), 0.175 * parent, torch.where(pos, 70.0, 24.0)), 1)
    r = (5 * parent).clamp_min(2000)
    broad = 10000 + 0.25 * mz.square()
    narrow = 400 + 0.04 * mz.square()
    d, e = d[:, None], e[:, None]
    drift = u + (e - v) * (mz / parent)
    modes = ((u, broad), (u, narrow), (drift, narrow + 825), (u + e - v, broad))
    return torch.stack([residual_density._component(d, e, r, center, var) for center, var in modes], -1) - 1


def density(basis, prob, mixing):
    fitted = 1 + (prob[:, None, :4] * basis).sum(-1)
    rival = 1 + mixing[:, None] * (fitted - 1)
    return fitted.log(), (fitted / rival).log()


def select(tims, n=N):
    member = tims.any(1)

    def read(rows):
        return rows[np.linspace(0, len(rows) - 1, min(n, len(rows)), dtype=np.int32)]

    return np.sort(np.r_[read(np.flatnonzero(member)), read(np.flatnonzero(~member))])


@torch.no_grad()
def block(net, x, where, a, b, pair, tims):
    peaks = torch.tensor(x)
    # Disregard absolute logit or identity. Apply the production input transform.
    recurrent = yield_reader.coincidences(peaks).bfloat16()
    exposure = ion_hazard.exposure_features(peaks)
    index = torch.tensor(where)
    features = torch.cat((exposure[index], recurrent[index].float()), 1)
    result = {}
    rows = torch.from_numpy(x[where]).double()
    direct = torch.tensor(a[where][:, 1], dtype=torch.float64)
    e = direct + torch.tensor(a[where][:, 2], dtype=torch.float64)
    alternative = torch.tensor(b[where][:, 1], dtype=torch.float64)
    f = alternative + torch.tensor(b[where][:, 2], dtype=torch.float64)
    matched = shifted(rows, direct, e)
    # Store rival differences only when both masses are unambiguous.
    keep = pair[where]
    competing = shifted(rows[keep], alternative[keep], f[keep])
    result.update(
        tims=tims[where],
        positive=x[where][:, 7] > 0,
        strong=x[where][:, 3] >= 0.01,
        repeated=recurrent[index][:, 0].float().numpy() >= np.log(1.5),
        primary=(a[where][:, 3] & 1) > 0,
        direct_mda=(direct * 0.01).numpy(),
        precursor_mda=(e * 0.01).numpy(),
        direct_ppm=(10 * direct / rows[:, 0]).numpy(),
        precursor_ppm=(10 * e / rows[:, 2]).numpy(),
        paired=keep,
    )
    for name, model in net.items():
        logits = model.precision(features).double()
        p = residual_background.coefficients(logits).double()
        q = logits[:, 5].sigmoid() if model.chemistry else torch.zeros_like(logits[:, 5])
        response = model.reliability(peaks, recurrent)[index]
        logp, lr = density(matched, p, q)
        _, against = density(competing, p[keep], q[keep])
        result[name + "_mixture"] = torch.cat((p[:, :4], 1 - p[:, :4].sum(1, keepdim=True)), 1).numpy()
        result[name + "_weight"] = response.numpy()
        result[name + "_mixing"] = q.numpy()
        result[name + "_logp"] = logp.numpy()
        result[name + "_lr"] = lr.numpy()
        differences = torch.zeros_like(lr)
        differences[keep] = lr[keep] - against
        result[name + "_margin"] = differences.numpy()
    return result


def summarize(parts):
    allx = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    groups = {}
    for domain, subset in (("tims", allx["tims"]), ("other", ~allx["tims"])):
        for sign, mode in (("positive", allx["positive"]), ("negative", ~allx["positive"])):
            for group, condition in (
                ("all", True),
                ("strong", allx["strong"]),
                ("repeat", allx["repeated"]),
                ("primary", allx["primary"]),
            ):
                sel = subset & mode & condition
                if not sel.any():
                    continue
                diff = sel & allx["paired"]
                record = dict(n=int(sel.sum()), distinct=int(diff.sum()))
                for measure in ("direct_mda", "direct_ppm", "precursor_mda", "precursor_ppm"):
                    v = allx[measure][sel]
                    record[measure] = [float(np.median(v)), float(np.median(np.abs(v)))]
                for m in trial.ARMS:
                    x = {}
                    for field in ("mixture", "weight", "mixing", "logp", "lr"):
                        x[field] = allx[m + "_" + field][sel].mean(0, dtype=np.float64).tolist()
                    if diff.any():
                        v = allx[m + "_margin"][diff]
                        x["margin"] = v.mean(0).tolist()
                        x["win"] = ((v > 0) + 0.5 * (v == 0)).mean(0).tolist()
                    record[m] = x
                groups[f"{domain}_{sign}_{group}"] = record
    return groups


def models():
    header = event_fit.verify(trial, PIN)
    path = Path(header["parent"]["artifact"])
    require(data.digest(path) == header["weights"], "unbound learned response")
    parameters = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    nets = {arm: trial.make(arm).eval() for arm in trial.ARMS}
    for arm, net in nets.items():
        net.load_state_dict(parameters[arm], strict=True)
    return nets, header


def run(scope):
    torch.set_num_threads(min(grant(), 4))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "fit.json"
    require(path.parent.resolve() == path.parent.absolute() and not path.exists(), "unexpected output")
    start = perf_counter()
    net, doc = models()
    proof = doc["inputs"]
    labels = fit_routes_target.load(proof["target"])
    archive = fit_routes_two.archive(proof["paths"])
    require(all(proof[k] == v for k, v in archive.proof.items()), "input release differs")
    v, t = archive.bridge, archive.paths
    q, own, other = slots(v, labels, archive.offsets.joint)
    width = v.index.shape[1]
    virtual = own // width
    rival = other // width
    source = sources(v, q)
    times = dict(verified=perf_counter() - start)
    print("verified", len(q), int((other >= 0).sum()), times, flush=True)
    first, second = (v.hit_off, v.hits), (t.off, t.hits)
    sample = min(256, len(own))
    setup = perf_counter()

    def signatures(s):
        return _signatures(s, first, second)

    small = signatures(own[:sample])
    times["cold"] = perf_counter() - setup
    a = np.concatenate((small, signatures(own[sample:])))
    b = signatures(other)
    nominal = (
        (v.channel[virtual] & 15 > 0)
        & (v.heavy[virtual] == 0)
        & (v.values[virtual, :, 6] == v.source.values[q, :, 6])
    )
    common = np.broadcast_to((rival == virtual)[:, None], nominal.shape)
    # The original adduct is used for eligibility only.
    x = v.values[virtual, :, :8]
    summary = census(x, source, nominal, a, b, common)
    times["census"] = perf_counter() - setup
    selected = select(source)
    mask = accepted(a, b, common)
    ratio = x[:, :, 0] / x[:, :, 2].clip(min=1)
    use = nominal & mask["unique"] & (ratio >= 0.10) & (ratio <= 0.80)
    keep = mask["different_mass"]
    parts = []
    before = perf_counter()
    for i in range(0, len(selected), 128):
        sl = selected[i : i + 128]
        parts.append(block(net, v.values[virtual[sl]], use[sl], a[sl], b[sl], keep[sl], source[sl]))
        if i == 0:
            times["first"] = perf_counter() - before
            print("profile", times, usage.process(), flush=True)
    densities = summarize(parts)
    times["response"] = perf_counter() - before
    docs = dict(
        fit=PIN,
        code=data.digest(__file__),
        inputs=archive.proof,
        coverage=summary,
        densities=densities,
        reached=len(q),
        with_rival=int((rival >= 0).sum()),
        common_profile=int(common[:, 0].sum()),
        owners_sample=len(selected),
        time=times,
        usage=usage.process(),
        scope=scope.report(),
    )
    with path.open("x") as stream:
        json.dump(docs, stream, sort_keys=True, indent=2, allow_nan=False)
    path.chmod(0o444)
    print(path, data.digest(path), docs["time"], docs["usage"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(scope.report())
