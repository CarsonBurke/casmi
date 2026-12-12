"""Measure the signed effect of scan calibration on unambiguous FIT products.

This is a CPU read of frozen weights. The previous exposure probe defines
the cohort and rival. Exact charged posterior products are computed in
float64, with both shifts and resolution separately disabled in place.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import precision_density, yield_reader
from scripts.discovery import event_fit, fit_routes_target, fit_routes_two, path_scan_table
from scripts.discovery import precision_path_fit as trial
from scripts.discovery import refit_model_data as data
from scripts.discovery import residual_mixture as exposure
from scripts.discovery.refit_model_data import require

OUT = Path("data/tmp/discovery_precision_mechanism_20261212")
PREVIOUS = "59459d345a6dbf33c18d0ad8b4aba380099d6acfef8292bf95fa11ffbfb9a112"
VERSIONS = ("zeroed", "shifts", "width", "joint")


def displacement(values):
    """Four counterfactuals holding mixture probabilities fixed."""
    u, v, width = values[:, 4:7].unbind(1)
    zero = torch.zeros_like(width)
    return (
        torch.stack((zero, u, zero, u), 1),
        torch.stack((zero, v, zero, v), 1),
        torch.stack((zero, zero, width, width), 1),
    )


def outcomes(peak, ticks, values):
    direct, loss = ticks.double().unbind(1)
    basis = precision_density.basis(
        direct[:, None], loss[:, None], peak[:, :1], peak[:, 2:3], *displacement(values)
    )
    density = 1 + (basis * values[:, None, :4]).sum(-1)
    null = 1 + (density - 1) * values[:, 7:8]
    return density.log(), (density / null).log()


@torch.no_grad()
def block(nets, peaks, context, a, b, use, distinct, tims):
    x = torch.tensor(peaks)
    recurrent = yield_reader.coincidences(x).bfloat16()
    ctx = torch.tensor(context).view(torch.bfloat16)
    select = torch.tensor(use)
    pair = torch.tensor(distinct[use])
    measured = x[select].double()
    truth = torch.tensor(a[use][:, 1:3]).double()
    rival = torch.tensor(b[use][:, 1:3]).double()
    direct, loss = truth.unbind(1)
    meta = direct + loss
    record = dict(
        tims=tims[use],
        positive=(measured[:, 7] > 0).numpy(),
        strong=(measured[:, 3] >= 0.01).numpy(),
        pair=pair.numpy(),
        repeated=(recurrent[select][:, 0].float() >= np.log(1.5)).numpy(),
        measured=torch.stack((direct, meta, loss), 1).numpy() * 0.01,
    )
    for key, net in nets.items():
        z = net.measurement.estimate(x, recurrent, ctx).reshape(*x.shape[:2], 8)[select].double()
        density, score = outcomes(measured, truth, z)
        _, competing = outcomes(measured[pair], rival[pair], z[pair])
        quality = net.reliability(x, (recurrent, net.encode(ctx.float())))[select]
        margin = torch.zeros_like(score)
        margin[pair] = score[pair] - competing
        u, v, w = z[:, 4:7].unbind(1)
        record[key + "_logp"] = density.numpy()
        record[key + "_lr"] = score.numpy()
        record[key + "_margin"] = margin.numpy()
        record[key + "_shift"] = torch.stack((u, v, v - u), 1).numpy() * 0.01
        record[key + "_width"] = w.exp().numpy()
        record[key + "_mix"] = z[:, :4].numpy()
        record[key + "_null"] = z[:, 7].numpy()
        record[key + "_quality"] = quality.numpy()
    return record


def summarize(parts):
    values = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out = {}
    for source, domain in (("tims", values["tims"]), ("other", ~values["tims"])):
        for sign, pol in (("positive", values["positive"]), ("negative", ~values["positive"])):
            for level, keep in (("strong", values["strong"]), ("all", True), ("repeat", values["repeated"])):
                select = domain & pol & keep
                pair = values["pair"] & select
                if not select.any():
                    continue
                observed = values["measured"][select]
                entry = dict(
                    n=int(select.sum()),
                    distinct=int(pair.sum()),
                    median=np.median(observed, axis=0).tolist(),
                    mae=np.median(abs(observed), axis=0).tolist(),
                )
                for name in trial.ARMS:
                    shift = values[name + "_shift"][select]
                    fields = dict(
                        shift=np.median(shift, axis=0).tolist(),
                        mae=np.median(abs(observed - shift), axis=0).tolist(),
                        width_quantiles=np.quantile(
                            values[name + "_width"][select], [0.1, 0.5, 0.9]
                        ).tolist(),
                    )
                    for key in ("logp", "lr", "width", "quality", "mix", "null"):
                        fields[key] = values[name + "_" + key][select].mean(0, dtype=np.float64).tolist()
                    if pair.any():
                        margin = values[name + "_margin"][pair]
                        fields["margin"] = margin.mean(0).tolist()
                        fields["wins"] = ((margin > 0) + 0.5 * (margin == 0)).mean(0).tolist()
                    entry[name] = fields
                out[f"{source}_{sign}_{level}"] = entry
    return out


def verify(pin):
    header = event_fit.verify(trial, pin)
    path = Path(header["parent"]["artifact"])
    require(data.digest(path) == header["weights"], "wrong precision weights")
    states = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    models = {a: trial.make(a).eval() for a in trial.ARMS}
    for a, net in models.items():
        net.load_state_dict(states[a], strict=True)
    proof = header["inputs"]
    archive = fit_routes_two.archive(proof["paths"])
    context, columns = path_scan_table.columns("fit")
    release = fit_routes_two.manifest(proof["paths"])[0]["binding"]
    require(
        all(proof[k] == v for k, v in archive.proof.items())
        and context["binding"]["ions"] == release["prior"]["ions"]
        and context["owners"] == proof["n"] == len(archive.bridge.source.owners)
        and proof["scan_context"] == path_scan_table.release.FIT,
        "misaligned physical context",
    )
    labels = fit_routes_target.load(proof["target"])
    return models, proof, archive, columns["features"].read()[0], labels


def run(pin, scope):
    torch.set_num_threads(min(4, grant()))
    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "fit.json"
    require(output.parent.absolute() == output.parent.resolve() and not output.exists(), "prior read")
    old = exposure.OUT / "fit.json"
    require(data.digest(old) == PREVIOUS, "changed comparison strata")
    previous = json.loads(old.read_text())
    nets, proof, archive, context, labels = verify(pin)
    v, t = archive.bridge, archive.paths
    owners, own, other = exposure.slots(v, labels, archive.offsets.joint)
    sources = exposure.sources(v, owners)
    selected = exposure.select(sources)
    require(
        previous["inputs"] == archive.proof
        and previous["reached"] == len(owners)
        and previous["owners_sample"] == len(selected),
        "different measured population",
    )
    q, own, other = (z[selected] for z in (owners, own, other))
    rows = own // v.index.shape[1]
    require(np.array_equal(v.owner[rows], q), "misaligned measured owner")
    setup = perf_counter()
    first, second = (v.hit_off, v.hits), (t.off, t.hits)
    a = exposure._signatures(own, first, second)
    b = exposure._signatures(other, first, second)
    x = v.values[rows]
    common = np.broadcast_to((rows == other // v.index.shape[1])[:, None], a.shape[:2])
    mask = exposure.accepted(a, b, common)
    nominal = ((v.channel[rows] & 15) > 0) & (v.heavy[rows] == 0) & (x[:, :, 6] == v.source.values[q, :, 6])
    ratio = x[:, :, 0] / x[:, :, 2].clip(min=1)
    use = nominal & mask["unique"] & (ratio >= 0.1) & (ratio <= 0.8)
    source = sources[selected]
    parts = []
    computing = perf_counter()
    for start in range(0, len(rows), 128):
        sl = slice(start, start + 128)
        parts.append(
            block(nets, x[sl], context[q[sl]], a[sl], b[sl], use[sl], mask["different_mass"][sl], source[sl])
        )
        if start == 0:
            sample = perf_counter() - computing
            print("first", sample, usage.process(), flush=True)
    result = summarize(parts)
    for key, row in result.items():
        prior = previous["densities"][key]
        require(
            (row["n"], row["distinct"]) == (prior["n"], prior["distinct"]),
            "different strong or rival cohort",
        )
    info = dict(
        fit=pin,
        inputs=proof,
        previous=PREVIOUS,
        code=data.digest(__file__),
        owners=len(q),
        outcomes=result,
        versions=list(VERSIONS),
        measures=["product", "metadata", "loss"],
        seconds=dict(
            setup=setup - started, slots=computing - setup, first=sample, response=perf_counter() - computing
        ),
        usage=usage.process(),
        scope=scope.report(),
    )
    with output.open("x") as out:
        json.dump(info, out, sort_keys=True, indent=2, allow_nan=False)
    output.chmod(0o444)
    print("confirmed", data.digest(output), info["seconds"], info["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    with usage.Scope() as scope:
        run(parser.parse_args().fit, scope)
    print(scope.report())
