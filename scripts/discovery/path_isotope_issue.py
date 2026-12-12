"""Read the released TRAIN menu once and retain only support statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes_bridge_graph as graph
from scripts.discovery import fit_routes_calibration as calibration
from scripts.discovery import fit_routes_two as release
from scripts.discovery import observed_bridge
from scripts.discovery import path_isotope as alias
from scripts.discovery import path_isotope_channels as channels
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_isotope_20261212")


def reduce_stats(archive, block=512):
    start = perf_counter()
    v, t = archive.bridge, archive.paths
    width = v.index.shape[1]
    cut = np.r_[0, np.flatnonzero(v.owner[1:] != v.owner[:-1]) + 1, len(v.owner)]
    count = len(cut) - 1
    require(np.array_equal(v.owner[cut[:-1]], np.arange(count)), "wrong physical order")
    code, params = calibration.profiles(v)
    carriers = observed_bridge.carriers()
    args = (
        v.owner,
        v.index,
        v.values,
        v.channel,
        code,
        params,
        carriers,
        (v.whole, v.cut_off, v.cuts, t.ring_off, t.ring),
        (v.hit_off, v.hits, v.isotope),
        (t.off, t.hits, t.isotope),
    )

    def window(i):
        lo, hi = cut[i], cut[min(count, i + block)]
        sel = slice(lo * width, hi * width + 1)
        largest = int((np.diff(v.hit_off[sel]) + np.diff(t.off[sel])).max())
        totals = alias.census(lo, hi, *args, largest)
        require(len(totals) == min(block, count - i), "bad owner window")
        live = totals[:, :, :1]
        mean = np.divide(totals, live, out=np.zeros_like(totals), where=live > 0)
        return np.stack((totals.sum(0), mean.sum(0), (mean * mean).sum(0)))

    cumulative = window(0)
    profile = dict(first_s=perf_counter() - start, first_events=int(cumulative[0, 0, 1]))
    begin = perf_counter()
    for i, summary in enumerate(graph.parallel(window, range(block, count, block))):
        cumulative += summary
        if i == 3:
            profile.update(
                warm_s=perf_counter() - begin, events=int(cumulative[0, 0, 1]) - profile["first_events"]
            )
            print("profile", profile, flush=True)
    require(cumulative[0, 0, 1] == len(v.hits) + len(t.hits), "lost K1/K2 paths")
    out = {}
    for group, values in zip(alias.STRATA, cumulative.swapaxes(0, 1), strict=True):
        raw, normalized, squares = values
        n = int(normalized[0])
        if not n:
            continue
        owner = normalized / n
        std = np.sqrt(np.maximum(squares / n - owner * owner, 0))
        fields = dict(total=raw, per_peak=raw / raw[0], per_owner=owner, owner_sd=std)
        out[group] = dict(
            owners=n, **{k: dict(zip(alias.FIELDS, v.tolist(), strict=True)) for k, v in fields.items()}
        )
    profile["elapsed_s"] = perf_counter() - start
    return out, profile


def measure(pin, scope):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / (pin + ".json")
    require(ROOT.resolve() == ROOT.absolute() and len(pin) == 64 and not path.exists(), "bad output")
    stats = {}
    archive = release.archive(pin, stats=stats)
    require(archive.proof["role"] == "fit", "FIT only")
    print("verified", stats, flush=True)
    groups, profile = reduce_stats(archive)
    start = perf_counter()
    extra = channels.audit(archive.bridge, archive.paths)
    profile["nonmodal_s"] = perf_counter() - start
    doc = dict(
        proof=archive.proof,
        stats=stats,
        profile=profile,
        groups=groups,
        channels=extra,
        source={
            f.name: data.digest(f)
            for f in map(Path, (__file__, alias.__file__, channels.__file__, calibration.__file__))
        },
        usage=usage.process(),
        scope=scope.report(),
    )
    content = json.dumps(doc, sort_keys=True, allow_nan=False, indent=2)
    with path.open("x") as handle:
        handle.write(content)
    path.chmod(0o444)
    print(path, data.digest(path), profile, extra, doc["usage"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    with usage.Scope() as scope:
        measure(parser.parse_args().pin, scope)
    print(scope.report())
