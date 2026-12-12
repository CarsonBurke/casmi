"""Independent arithmetic on signed FIT products and explicit location calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numba import njit

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import (
    event_fit,
    fit_routes_calibration,
    fit_routes_target,
    fit_routes_two,
    observed_bridge,
    path_isotope,
    path_scan_table,
)
from scripts.discovery import physical_centers_fit as trial
from scripts.discovery import precision_mechanism as earlier
from scripts.discovery import refit_model_data as data
from scripts.discovery import residual_mixture as sampling
from scripts.discovery.refit_model_data import require

OUT = Path("data/tmp/discovery_physical_centers_read_20261212")
PREVIOUS = "31182fef3d1f93c38820fd730a01a09d329522fc76919a2a7b130a359df602a9"
AUDIT = (
    "uncensored",
    "censored",
    "direct_mismatch",
    "loss_mismatch",
    "wrong_electron",
    "retained_heavy",
    "wrong_heavy",
    "direct_max",
    "loss_max",
    "closure_max",
)
MASSES = chem.ELEMENT_MASSES


@njit(cache=True)
def _audit(slots, index, values, code, params, carriers, inventory, first, second):
    whole, cut_off, cuts, ring_off, ring = inventory
    out = np.zeros((2, 2, 2, len(AUDIT)), np.float64)
    for slot in slots:
        q = slot // index.shape[1]
        m = index.ravel()[slot]
        full = path_isotope.packed(whole[m], 8)
        bridges = cuts[cut_off[m] : cut_off[m + 1]]
        arcs = ring[ring_off[m] : ring_off[m + 1]]
        for branch in range(2):
            off, hits, labels = first if branch == 0 else second
            for j in range(off[slot], off[slot + 1]):
                h = hits[j]
                point = h[0]
                obs = values[q, point]
                meta = params[code[q, point]]
                ad = carriers[int(obs[6])]
                z = np.int64(ad[16])
                heavy = int(meta[3])
                held = int(labels[j])
                if held > heavy or z != obs[7] or abs(z) != 1:
                    raise ValueError("misaligned charge or retained isotope count")
                s = out[branch, int(z > 0), int(heavy > 0)]
                d = np.int16(h[4] + 256 * h[5])
                loss = np.int16(h[6] + 256 * h[7])
                if d in (-32768, 32767) or loss in (-32768, 32767):
                    s[1] += 1
                    continue
                s[0] += 1
                step = meta[0] / heavy if heavy else 0.0
                x, y, w, _, _ = path_isotope._key(branch == 0, h, held, 1, ad, full, bridges, arcs)
                product = path_isotope._mass(x, y, w, step) - z * chem.ELECTRON
                parent = meta[0] - z * chem.ELECTRON
                for k in range(16):
                    parent += (np.int64(whole[m, 8 + k]) + ad[k]) * MASSES[k]
                direct = (np.float64(obs[0]) - product) * 1e5
                lost = (np.float64(obs[1]) - (parent - product)) * 1e5
                precursor = (np.float64(obs[2]) - parent) * 1e5
                a, b = abs(direct - d), abs(lost - loss)
                # Integer quantization ±.5 tick. On isotope reassignment
                # the projected scalar is rounded once back to float32.
                bound_d = 0.5001 + (2.0**-24 * abs(obs[0] - held * step) * 1e5 if held else 0.0)
                bound_l = 0.5001 + (
                    2.0**-24 * abs(obs[1] - (heavy - held) * step) * 1e5 if held < heavy else 0.0
                )
                s[2] += a > bound_d
                s[3] += b > bound_l
                s[4] += abs(direct - z * chem.ELECTRON * 1e5 - d) > bound_d
                s[5] += held > 0
                s[6] += held > 0 and abs(direct + step * held * 1e5 - d) > bound_d
                s[7] = max(s[7], a)
                s[8] = max(s[8], b)
                s[9] = max(s[9], abs(precursor - d - loss))
    return out


def audit(v, t, slots):
    code, params = fit_routes_calibration.profiles(v)
    stats = _audit(
        slots,
        v.index,
        v.values,
        code,
        params,
        observed_bridge.carriers(),
        (v.whole, v.cut_off, v.cuts, t.ring_off, t.ring),
        (v.hit_off, v.hits, v.isotope),
        (t.off, t.hits, t.isotope),
    )
    table = {}
    for j in range(2):
        for z, charge in enumerate(("negative", "positive")):
            for k, flag in enumerate(("ordinary", "isotope")):
                row = stats[j, z, k]
                table[f"k{j + 1}_{charge}_{flag}"] = dict(zip(AUDIT, row.tolist(), strict=True))
    return table


def summarize(parts):
    """Prior cohort, retaining an additional adduct breakdown."""
    v = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out = {}
    for domain, in_group in (("tims", v["tims"]), ("other", ~v["tims"])):
        for sign, pol, adduct in (
            ("positive", v["positive"], "[M+H]+"),
            ("negative", ~v["positive"], "[M-H]-"),
        ):
            proton = v["carrier"] == observed_bridge.ADDUCTS.index(adduct)
            for level, keep in (
                ("all", True),
                ("repeat", v["repeated"]),
                ("strong", v["strong"]),
                ("proton_strong", v["strong"] & proton),
                ("other_strong", v["strong"] & ~proton),
            ):
                select = in_group & pol & keep
                if not select.any():
                    continue
                pair = select & v["pair"]
                observed = v["measured"][select]
                entry = dict(
                    n=int(select.sum()),
                    distinct=int(pair.sum()),
                    observed=np.median(observed, axis=0).tolist(),
                    mae=np.median(abs(observed), axis=0).tolist(),
                )
                for name in trial.ARMS:
                    shift = v[name + "_shift"][select]
                    item = dict(
                        mean=shift.mean(0).tolist(),
                        median=np.median(shift, axis=0).tolist(),
                        mae=np.median(abs(observed - shift), axis=0).tolist(),
                    )
                    for key in ("quality", "logp", "lr", "width", "mix", "null"):
                        item[key] = v[name + "_" + key][select].mean(0, dtype=np.float64).tolist()
                    if pair.any():
                        against = v[name + "_margin"][pair]
                        item["margin"] = against.mean(0).tolist()
                        item["wins"] = ((against > 0) + 0.5 * (against == 0)).mean(0).tolist()
                    entry[name] = item
                out[f"{domain}_{sign}_{level}"] = entry
    return out


def verify(pin):
    header = event_fit.verify(trial, pin)
    path = Path(header["parent"]["artifact"])
    require(data.digest(path) == header["weights"], "different calibrated center weights")
    params = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    nets = {k: trial.make(k).eval() for k in trial.ARMS}
    for k, net in nets.items():
        net.load_state_dict(params[k], strict=True)
    proof = header["inputs"]
    archive = fit_routes_two.archive(proof["paths"])
    labels = fit_routes_target.load(proof["target"])
    context, columns = path_scan_table.columns("fit")
    source = fit_routes_two.manifest(proof["paths"])[0]["binding"]
    require(
        all(proof[k] == v for k, v in archive.proof.items())
        and context["binding"]["ions"] == source["prior"]["ions"]
        and context["owners"] == proof["n"] == len(archive.bridge.source.owners)
        and proof["scan_context"] == path_scan_table.release.FIT,
        "unused source addresses",
    )
    return nets, proof, archive, columns["features"].read()[0], labels


def run(pin, scope):
    torch.set_num_threads(min(4, grant()))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "fit.json"
    require(path.parent.absolute() == path.parent.resolve() and not path.exists(), "prior publication")
    started = perf_counter()
    old = earlier.OUT / "fit.json"
    require(data.digest(old) == PREVIOUS, "different signed cohort")
    previous = json.loads(old.read_text())
    nets, proof, archive, context, labels = verify(pin)
    require(proof == previous["inputs"], "different physical inputs")
    v, t = archive.bridge, archive.paths
    owners, own, other = sampling.slots(v, labels, archive.offsets.joint)
    sources = sampling.sources(v, owners)
    selected = sampling.select(sources)
    width = v.index.shape[1]
    heavy = np.flatnonzero(v.heavy[own // width].any(1))
    checks = np.union1d(selected, heavy)
    ready = perf_counter()
    print("ready", ready - started, len(checks), len(heavy), flush=True)
    audit_report = audit(v, t, own[checks])
    print("audit", audit_report, flush=True)
    require(
        all(
            row["direct_mismatch"] == row["loss_mismatch"] == 0
            and row["wrong_electron"] == row["uncensored"]
            and row["retained_heavy"] == row["wrong_heavy"]
            for row in audit_report.values()
        ),
        "signed charge or isotope discrepancy",
    )
    checked = perf_counter()
    q, own, other = (x[selected] for x in (owners, own, other))
    source = sources[selected]
    rows = own // width
    require(len(q) == previous["owners"] and np.array_equal(v.owner[rows], q), "changed truth roster")
    first, second = (v.hit_off, v.hits), (t.off, t.hits)
    a = sampling._signatures(own, first, second)
    b = sampling._signatures(other, first, second)
    x = v.values[rows]
    common = np.broadcast_to((rows == other // width)[:, None], a.shape[:2])
    mask = sampling.accepted(a, b, common)
    nominal = ((v.channel[rows] & 15) > 0) & (v.heavy[rows] == 0) & (x[:, :, 6] == v.source.values[q, :, 6])
    ratio = x[:, :, 0] / x[:, :, 2].clip(min=1)
    use = nominal & mask["unique"] & (ratio >= 0.1) & (ratio <= 0.8)
    parts = []
    computing = perf_counter()
    for i in range(0, len(q), 128):
        sl = slice(i, i + 128)
        p = earlier.block(
            nets, x[sl], context[q[sl]], a[sl], b[sl], use[sl], mask["different_mass"][sl], source[sl]
        )
        p["carrier"] = x[sl, :, 6][use[sl]]
        parts.append(p)
        if i == 0:
            sample = perf_counter() - computing
            print("sample", sample, usage.process(), flush=True)
    outcomes = summarize(parts)
    for key, parent in previous["outcomes"].items():
        current = outcomes[key]
        require(
            (current["n"], current["distinct"]) == (parent["n"], parent["distinct"]),
            "different assignment cohort",
        )
    doc = dict(
        code=data.digest(__file__),
        fit=pin,
        inputs=proof,
        previous=PREVIOUS,
        versions=list(earlier.VERSIONS),
        measures=["product", "metadata", "loss"],
        owners=len(q),
        outcomes=outcomes,
        audit=audit_report,
        audited=len(checks),
        heavy=len(heavy),
        seconds=dict(
            setup=ready - started,
            arithmetic=checked - ready,
            slots=computing - checked,
            first=sample,
            response=perf_counter() - computing,
        ),
        usage=usage.process(),
        scope=scope.report(),
    )
    with path.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2, sort_keys=True)
    path.chmod(0o444)
    print("confirmed", data.digest(path), doc["seconds"], doc["usage"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", required=True)
    with usage.Scope() as scope:
        run(p.parse_args().fit, scope)
    print(scope.report())
