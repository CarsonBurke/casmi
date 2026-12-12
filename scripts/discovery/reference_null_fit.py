"""Isolate same-source rival exposure from reversing the acquisition split."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import analog_memory_inputs as inputs
from scripts.discovery import panel_spectra
from scripts.discovery import raw_references_alternate as pairs
from scripts.discovery import raw_references_match as match
from scripts.discovery import reference_odds as model
from scripts.discovery import reference_odds_fit as first
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_reference_null_20261212")
ARMS = ("all_sources", "cross_only")


def binding():
    return dict(
        schema="reference.coupled-availability.v1",
        inputs=first.binding(),
        source=digest(__file__),
        views=list(ARMS),
        role="fit",
    )


def reverse(owner, source, profile):
    earlier, previous, many, _ = first.queries(owner, source)
    # The other orientation of each multi-source comparison. Keep natural null
    # single-source owners entirely disjoint from the original argument.
    held = np.zeros_like(previous)
    np.maximum.at(held, owner, source)
    require(np.array_equal(many, held > previous), "unknown query split")
    remaining = np.setdiff1d(np.flatnonzero(~many), earlier, assume_unique=True)
    singles = remaining[np.linspace(0, len(remaining) - 1, min(len(remaining), first.SINGLE), dtype=int)]
    chosen = np.union1d(np.flatnonzero(many), singles)
    if profile:
        chosen = chosen[::32]
    keep = np.zeros(len(held), bool)
    keep[chosen] = True
    take = np.flatnonzero(keep[owner] & (source == held[owner]))
    require(
        (previous[owner[take][many[owner[take]]]] != source[take][many[owner[take]]]).all()
        and not np.isin(singles, earlier).any(),
        "reused query",
    )
    return held, chosen, take, many & keep


def roster(profile):
    approved, route = inputs.groups()
    frame = inputs.metadata("fit")
    names, owner = np.unique(frame["mol_id"].to_numpy(), return_inverse=True)
    require(np.array_equal(names, approved) and len(frame) == 424020, "unexpected evidence")
    _, src = np.unique(frame["lib"].to_numpy(), return_inverse=True)
    held, chosen, selected, many = reverse(owner, src, profile)
    pmz = frame["precursor_mz"].to_numpy().astype(float)
    physical = frame["scan"].to_numpy().astype(np.int64)
    mode = match.modes(frame["mode"])
    peaks = SimpleNamespace(
        **{
            k: panel_spectra._array(panel_spectra.CORPUS, k, d)
            for k, d in (("mz", "<f8"), ("intensity", "<f4"), ("peak_off", "<i8"))
        }
    )
    lengths = peaks.peak_off[physical + 1] - peaks.peak_off[physical]
    require(np.array_equal(lengths, frame["n_peaks"].to_numpy()), "fit calibration peak axis")
    n = np.bincount(owner[selected], minlength=len(names))[chosen]
    native = first.compact(peaks, physical[selected])
    q = SimpleNamespace(
        owner=np.repeat(np.arange(len(n)), n),
        starts=np.r_[np.int64(0), n.cumsum()],
        pmz=pmz[selected],
        mode=mode[selected],
        native=native,
        clean=native,
    )
    blocked, visits = first.transitive(physical, owner, pmz, src, held, many, peaks)
    # Contact routing is by the actual physical scan address. Every query
    # acquisition of this source is removed even if its polarity never matches.
    query_index = np.full(len(owner), -1)
    query_index[selected] = q.owner
    order = np.argsort(pmz, kind="stable")
    index = SimpleNamespace(precursor_mz=pmz[order], is_neg=mode[order] < 0)
    qi, ri = match.windows(index, q, np.ones(len(owner), bool), False)
    ri = order[ri]
    keep = q.owner[qi] != query_index[ri]
    qi, ri = qi[keep], ri[keep]
    stats = dict(
        owners=len(n),
        multi=int(many.sum()),
        held=sha(physical[selected]),
        observations=len(selected),
        excluded=int((~keep).sum()),
        checks=visits,
        windows=len(ri),
    )
    print("census", stats, usage.process(), flush=True)
    return SimpleNamespace(
        q=q,
        selected=selected,
        qi=qi,
        ri=ri,
        scans=physical,
        peaks=peaks,
        lengths=lengths,
        pmz=pmz,
        src=src,
        owner=owner,
        chosen=chosen,
        folds=route[chosen],
        blocked=blocked,
        carrier=frame["adduct"].to_numpy(),
        stats=stats,
    )


def measure(r):
    qi, ri = r.qi, r.ri
    rows, rev = np.unique(ri, return_inverse=True)
    flags, x = pairs.pair_blocks(r.q, r.pmz[rows], r.scans[rows], r.peaks, qi, rev)
    who = r.q.owner[qi]
    same = r.owner[ri] == r.chosen[who]
    flags[same & r.blocked[ri]] |= 16
    stride = int(r.owner[-1] + 1)
    code = who * stride + r.owner[ri]
    group = code * (r.src.max() + 1) + r.src[ri]
    veto = np.isin(group, np.unique(group[flags > 0]), kind="sort")
    a, b = r.selected[qi[~veto]], ri[~veto]
    cross = r.src[a] != r.src[b]
    require((cross | ~same[~veto]).all(), "same library positive")
    ppm = (r.pmz[b] / r.pmz[a] - 1) * 1e6
    values = np.column_stack([x[~veto], ppm, r.carrier[a] == r.carrier[b]]).astype(np.float32)
    r.stats.update(
        donors=len(rows),
        contacts=int(veto.sum()),
        outside_source=int(cross.sum()),
        within_source=int((~cross).sum()),
    )
    return SimpleNamespace(code=code[~veto], stride=stride, values=values, a=a, b=b, cross=cross)


def feature_set(r, m, cross):
    select = m.cross if cross else slice(None)
    code, link = np.unique(m.code[select], return_inverse=True)
    owner, key = np.divmod(code, m.stride)
    pos = r.chosen[owner] == key
    a, b = m.a[select], m.b[select]
    x = model.encode(link, r.scans[a], r.scans[b], m.values[select], r.lengths[a], r.lengths[b])
    count = np.bincount(owner, minlength=len(r.chosen))
    stats = dict(
        keys=len(x),
        supervised=int(pos.sum()),
        with_rivals=int((count[owner[pos]] > 1).sum()),
        natural_null=int((count > 0).sum() - pos.sum()),
        features=sha(x),
        positive_axis=sha(owner[pos]),
    )
    return x, owner, pos, stats


def main(profile):
    root = ROOT / "fit"
    require(profile or not root.exists(), "already fitted")
    r = roster(profile)
    m = measure(r)
    print("pairs", r.stats, usage.process(), flush=True)
    audit = {}
    weights = {}
    for arm in ARMS:
        x, owner, pos, stats = feature_set(r, m, arm == "cross_only")
        if not profile:
            stats["check"] = first.validate(x, owner, pos, r.folds)
            weights[arm], stats["loss"] = model.fit(x, owner, pos)
        print(arm, stats, usage.process(), flush=True)
        audit[arm] = stats
    require(len({a["positive_axis"] for a in audit.values()}) == 1, "mismatched supported identities")
    if profile:
        return
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        np.savez(stage / "weights.npz", **weights)
        info = dict(binding=binding(), stats=r.stats, audit=audit, weights=digest(stage / "weights.npz"))
        (stage / "receipt.json").write_text(json.dumps(info, indent=2, sort_keys=True))
        stage.rename(root)
    print("released", digest(root / "receipt.json"))


def load(pin):
    root = ROOT / "fit"
    require(digest(root / "receipt.json") == pin, "wrong likelihood law")
    info = json.loads((root / "receipt.json").read_text())
    require(info["binding"] == binding() and digest(root / "weights.npz") == info["weights"], "invalid model")
    with np.load(root / "weights.npz", allow_pickle=False) as f:
        require(tuple(f.files) == ARMS, "changed arms")
        return dict(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("profile", "fit"))
    with usage.Scope() as scope:
        main(p.parse_args().action == "profile")
    print(scope.report())
