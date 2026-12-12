"""Bound the measured input shift on the authenticated production supplement."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import deployment_inputs as reader
from scripts.discovery import deployment_menu_projection as projection
from scripts.discovery import deployment_release as release
from scripts.discovery import prospective_frame as raw
from scripts.discovery import prospective_streaming as stream
from scripts.discovery import raw_measurement_support as model
from scripts.discovery import raw_measurement_views as views
from scripts.discovery.prospective_frame import require, sha

ORIGIN = "19fa555b3bf58f1601cccbb7df326f947a6dd3da9f078b2b2217a9fad3320769"
SIGN = "3898c4e9ddc0e241fdeca49c138c2194c6cfcabca330391c217b43c6be8f51d9"
OBSERVATIONS = "537801742aa0c43e7aea4a4d9d1b735f70703cd53a203ad37dca4b76c9de8fc8"
BOUNDED = "c41a95b4a9aabf34ae6c007ed8c999703d8a71fb2ea1448292317192ae7652dd"
OUTPUT = reader.ROOT.parent.parent / "raw_loss.json"


def axis(batch):
    """Bind the origin mapping and recover only ordinals of measurements on this issue."""
    root = reader.ROOT.parent / "provenance"
    custody = json.loads(reader.read(root / "receipt.json", ORIGIN))
    original = json.loads(reader.read(reader.ROOT / "receipt.json", release.SHA))
    measured = json.loads(reader.read(projection.ROOT / "receipt.json", OBSERVATIONS))
    verified = json.loads(reader.read(stream.ROOT / "bounded.json", BOUNDED))
    require(
        custody["role"] == "custody"
        and custody["measurements"] == measured["binding"]["measured"] == release.SHA
        and original["policy"] == reader.ROLE
        and original["polarity"] == custody["binding"]["polarity"] == SIGN
        and verified["frame"] == stream.custody.FRAME_SHA
        and verified["producer"] == sha(stream.__file__)
        and not verified["baseline"],
        "measurement release changed",
    )
    source = root / "origin.parquet"
    require(source.resolve() == source.absolute() and sha(source) == custody["origin"], "untrusted mapping")
    table = pl.read_parquet(source, columns=["scan", "spec_id"])
    require(len(table) == len(batch), "wrong recording count")
    native = table["scan"].to_numpy()
    selected = np.flatnonzero(native < stream.PREFIX)
    global_rows = table["spec_id"].to_numpy()[selected]
    physical, known = stream.locations()
    require(
        len(selected) == custody["binding"]["sources"]["prefix"]
        and len(np.unique(global_rows)) == len(selected)
        and np.array_equal(physical[global_rows], native[selected])
        and np.array_equal(known[native[selected]], np.diff(batch.peak_off)[selected]),
        "invalid recording projection",
    )
    approved = np.full(stream.TOTAL, -1, np.int32)
    approved[global_rows] = selected
    return approved


def authenticate():
    frame = json.loads(reader.read(raw.FRAME / "frame.json", stream.custody.FRAME_SHA))
    stat = raw.RAW.stat()
    require(
        frame["producer"] == sha(raw.__file__)
        and stat.st_size == frame["raw_bytes"]
        and stat.st_mtime_ns == frame["raw_mtime_ns"]
        and raw.physical_digest(raw.RAW) == (frame["sha256"], frame["bytes"]),
        "changed observation pages",
    )
    return stat


def summarize(scan):
    n = len(scan)
    if not n:
        return {"scans": 0}
    pos, high, far, tail, total, first, beyond, weak, lead, edit, ignored = scan.T
    lost = high + tail
    affected = lost > 0
    amount = (first[affected] + weak[affected]) / total[affected]
    return dict(
        scans=n,
        changed=int(affected.sum()),
        changed_rate=float(affected.mean()),
        above_512=int((pos > 512).sum()),
        above_plus2=int((high > 0).sum()),
        above_plus2_2=int((far > 0).sum()),
        stored_tail_clip=int((tail > 0).sum()),
        both=int(((high > 0) & (tail > 0)).sum()),
        above_512_and_plus2=int(((pos > 512) & (high > 0)).sum()),
        raw_peaks=int(pos.sum()),
        excluded_peaks=int(lost.sum()),
        excluded_share=float(lost.sum() / pos.sum()),
        high_peaks=int(high.sum()),
        far_peaks=int(far.sum()),
        weak_peaks=int(tail.sum()),
        raw_peak50_95_max=np.quantile(pos, [0.5, 0.95, 1]).tolist(),
        changed_peak_leader=int(lead.sum()),
        strict_power_or_order_only=int(((edit > 0) & ~affected).sum()),
        nonpositive_or_nonfinite=int(ignored.sum()),
        intensity_removed_scanmean=float(((first + weak) / total).mean()),
        intensity_far_scanmean=float((beyond / total).mean()),
        intensity_high_scanmean=float((first / total).mean()),
        intensity_weak_scanmean=float((weak / total).mean()),
        intensity_excluded_affected50_95=np.quantile(amount, [0.5, 0.95]).tolist() if len(amount) else [],
        affected_above_10pct=int((amount > 0.10).sum()),
    )


def groups(release, stats, features):
    batch = release.batch
    start = batch.owner_offsets[:-1]
    covered = stats[:, views.POS] > 0
    positive = release.polarity > 0
    free = release.formula[:, chem.ELEMENT_INDEX["N"]] == 0
    rich = free & (release.formula[:, chem.ELEMENT_INDEX["O"]] >= 4)
    energy = np.isfinite(batch.ce).sum(1)
    value = np.nansum(batch.ce, axis=1)
    owner = np.repeat(np.arange(len(free)), np.diff(batch.owner_offsets))
    conditions = dict(
        all=covered,
        free=free[owner],
        rich=rich[owner],
        with_n=~free[owner],
        positive=positive,
        negative=~positive,
        rich_positive=rich[owner] & positive,
        rich_negative=rich[owner] & ~positive,
        ce_unknown=energy == 0,
        ce_below20=(energy == 1) & (value < 20),
        ce_20_35=(energy == 1) & (value >= 20) & (value < 35),
        ce_above35=(energy == 1) & (value >= 35),
        ce_multiple=energy > 1,
    )
    scans = {k: summarize(stats[covered & condition]) for k, condition in conditions.items()}

    def any_owner(mask):
        return np.logical_or.reduceat(mask, start)

    active = any_owner(covered)
    changed = any_owner((stats[:, views.HIGH] + stats[:, views.TAIL]) > 0)
    clipped = any_owner(stats[:, views.TAIL] > 0)
    high = any_owner(stats[:, views.HIGH] > 0)
    owners = dict(
        all=np.ones(len(active), bool),
        prefix=active,
        affected=changed,
        suffix_only=~active,
        mixed_sign=any_owner(positive) & any_owner(~positive),
        only_weak=clipped & ~high,
        only_high=high & ~clipped,
        high_and_weak=high & clipped,
        near_or_weak=changed & ~any_owner(stats[:, views.FAR] > 0),
    )
    for name, mask in conditions.items():
        if name != "all":
            owners[name] = active & ~any_owner(~mask)
    by_group = {
        key: dict(total=model.summarize(features[mask]), affected=model.summarize(features[mask & changed]))
        for key, mask in owners.items()
    }
    return dict(scans=scans, owners=by_group)


def analyze(scope):
    require(not OUTPUT.exists(), "diagnostic already complete")
    approved = release.load()
    positions = axis(approved.batch)
    stat = authenticate()
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        layer = views.collect(approved.batch, positions, Path(tmp))
        require(raw.RAW.stat() == stat, "changed during issue")
        source = projection.load(OBSERVATIONS)
        results, support = model.compare(approved.batch, layer, source)
        del source
        report = groups(approved, layer.details, results)
        require(
            report["scans"]["all"]["scans"] == (positions >= 0).sum()
            and not report["owners"]["suffix_only"]["affected"]["owners"],
            "missing owner or foreign acquisition",
        )
        profile = dict(recovery=layer.profile, support=support)
        del layer
    doc = dict(
        schema="casmi.custody.measurement_support.v1",
        role="production-only aggregate",
        allow_training=False,
        allow_evaluation=False,
        allow_promotion=False,
        issued=release.SHA,
        observations=OBSERVATIONS,
        provenance=ORIGIN,
        guard=SIGN,
        stream=BOUNDED,
        code=sha(__file__),
        links={
            m.__name__: sha(m.__file__)
            for m in (reader, release, views, views.corpus, model, model.sparse, model.ions, projection)
        },
        **report,
        profile=profile,
        process=usage.process(),
        cost=scope.report(),
    )
    with OUTPUT.open("x") as out:
        out.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(
        sha(OUTPUT), report["scans"]["all"], report["owners"]["affected"]["total"], profile, usage.process()
    )


if __name__ == "__main__":
    with usage.Scope() as budget:
        analyze(budget)
    print(budget.report())
