"""Attribute issued acquisition differences to represented conditions and inspect the frozen selector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import acquisition_hazard_issue as trial
from scripts.discovery import event_fit, panel_ancestry, rel_ions, yield_reader_issue, yield_reissue
from scripts.discovery import event_grade as grade
from scripts.discovery import path_alias_grade as audit
from scripts.discovery.refit_model_data import require, sha

PINS = {
    "receiver": "51e119ec74c83f26eb532b565477b7cf026938a8a2532451f5d46a3a5010f586",
    "historical": "198b575ce070b71602126084156d2a02a33487ba4838fd1493f111ac2e27cbc7",
}
FEATURES = {
    "carrier": (*range(22), 23, 39),
    "energy": (24, *range(26, 32), 40, 42),
    "precursor": (22, 25, 34, 41),
    "ions": (32, 33, 35, 36, 37, 38, 43, 44, 45, 46, 47),
}
INTERACTIONS = (
    ("multi", "single"),
    ("polarity_change", "polarity_same"),
    ("carrier_change", "carrier_same"),
    ("energy_change", "energy_same"),
    ("precursor_depleted", "precursor_retained"),
)


def conditions(x):
    """One row per represented scan, ignoring padded marks and preserving missing energies."""
    active = x[:, :, 2] > 0
    n, width = active.shape
    require(active.any(1).all() and x.shape[2] == 16 and np.isfinite(x).all(), "invalid observed peaks")
    row, peak = np.nonzero(active)
    scans = x[np.arange(n), active.argmax(1), 9].astype(np.int64)
    sid = x[row, peak, 5].astype(np.int64)
    require(
        ((scans[row] == x[row, peak, 9]) & (sid == x[row, peak, 5]) & (sid >= 0) & (sid < scans[row])).all(),
        "wrong scan counts",
    )
    _, first, local, weight = np.unique(
        row * scans.max() + sid, return_index=True, return_inverse=True, return_counts=True
    )
    owner, ion = row[first], peak[first]
    values = x[owner, ion]
    represented = np.bincount(owner, minlength=n)
    require(
        np.array_equal(represented, np.minimum(scans, width))
        and np.all((values[:, 8] >= 0) & (values[:, 8] <= 6)),
        "incomplete or invalid scan coverage",
    )
    for col in (2, 6, 7, 8, *range(10, 16)):
        require((x[row, peak, col] == values[local, col]).all(), "inconsistent scan metadata")
    detected = np.bincount(local[np.abs(x[row, peak, 1]) < 0.03], minlength=len(first)) > 0
    start = np.cumsum(represented) - represented
    next_scan = start[owner] + (np.arange(len(first)) + 1 - start[owner]) % represented[owner]

    def some(test):
        return np.logical_or.reduceat(test, start)

    def changes(field):
        return some(field != field[next_scan])

    known = values[:, 8] > 0
    ce = values[:, 10:].sum(1, dtype=float) / np.maximum(1, values[:, 8])
    low = np.minimum.reduceat(ce, start)
    high = np.maximum.reduceat(ce, start)
    low_visible = some(detected & (ce == low[owner]))
    high_visible = some(detected & (ce == high[owner]))
    carrier = changes(values[:, 6])
    polarity = changes(values[:, 7])
    multi = represented > 1
    all_known = ~some(~known)
    fixed = multi & ~carrier & all_known
    varying = fixed & (low < high)
    masks = dict(
        all=represented > 0,
        single=~multi,
        multi=multi,
        two=scans == 2,
        three_to_five=(scans >= 3) & (scans <= 5),
        six_to_ten=(scans >= 6) & (scans <= 10),
        over_ten=scans > 10,
        partial_input=represented < scans,
        polarity_change=polarity,
        polarity_same=multi & ~polarity,
        carrier_change=carrier,
        carrier_same=multi & ~carrier,
        energy_missing=multi & ~some(known),
        energy_partial=multi & some(known) & ~all_known,
        energy_change=varying,
        energy_same=fixed & (low == high),
        precursor_depleted=varying & low_visible & ~high_visible,
        precursor_retained=varying & low_visible & high_visible,
        precursor_low_missing=varying & ~low_visible,
    )
    return SimpleNamespace(
        masks=masks,
        owner=owner,
        ion=ion,
        start=start,
        weight=weight,
        next_scan=next_scan,
        scans=scans,
        represented=represented,
    )


def read_selector(fit):
    doc = event_fit.verify(trial.TRAIN, fit)
    path = Path(doc["parent"]["artifact"])
    identity = panel_ancestry._identity(path)
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(tuple(weights) == trial.TRAIN.ARMS, "different learned arms")
    net = trial.TRAIN.make("scan").eval()
    net.load_state_dict(weights["scan"])
    require(panel_ancestry._identity(path) == identity, "changed fitted selector")
    return net.select


@torch.inference_mode()
def sensitivity(x, scans, selector, block=256):
    """FP32 replay at the signed BF16 input. No candidate or ground truth enters this calculation."""
    features = torch.empty((len(scans.owner), 48))
    for begin in range(0, len(x), block):
        section = slice(begin, begin + block)
        first, last = np.searchsorted(scans.owner, [begin, begin + block])
        keep = slice(first, last)
        context = trial.TRAIN.model.cache(torch.tensor(x[section]))
        features[keep] = context[scans.owner[keep] - begin, scans.ion[keep]]
    require(
        sorted(i for cols in FEATURES.values() for i in cols) == list(range(features.shape[1])), "bad blocks"
    )
    probs = selector(features).softmax(-1).numpy()
    require(np.isfinite(probs).all() and np.allclose(probs.sum(1), 1), "invalid regime selector")
    peak_count = np.add.reduceat(scans.weight, scans.start)
    weight = scans.weight / peak_count[scans.owner]

    def average(x):
        return np.add.reduceat(x * weight, scans.start, axis=0)

    pooled = np.add.reduceat(probs * weight[:, None], scans.start, axis=0)
    next_scan = scans.next_scan

    def tv(alt):
        return average(np.abs(probs - alt).sum(1) / 2)

    mode = probs.argmax(1)
    out = dict(
        within=tv(pooled[scans.owner]),
        switch=np.logical_or.reduceat(mode[next_scan] != mode, scans.start),
        next_scan=tv(probs[next_scan]),
        peak_probability=average(probs.max(1)),
        entropy=average(-(probs * np.log(probs.clip(1e-30))).sum(1)),
        effective=np.exp(-(pooled * np.log(pooled.clip(1e-30))).sum(1)),
    )
    for name, columns in FEATURES.items():
        altered = features.clone()
        altered[:, columns] = features[:, columns][next_scan]
        out[name] = tv(selector(altered).softmax(-1).numpy())
    return pooled.mean(0), out


def interactions(family, groups, delta, draws, minimum=20):
    """Bootstrap differences of owner means, recomputing both denominators on each shared draw."""
    _, g = np.unique(family, return_inverse=True)
    k = g.max() + 1
    eligible, stats = [], []
    for a, b in INTERACTIONS:
        left, right = groups[a], groups[b]
        require(not np.any(left & right), "overlapping comparator")
        counts = np.stack([np.bincount(g[s], minlength=k) for s in (left, right)])
        if (counts > 0).sum(1).min() < minimum:
            continue
        eligible.append(f"{a} - {b}")
        for mask, n in zip((left, right), counts, strict=True):
            stats.extend((n, *(np.bincount(g[mask], x[mask], minlength=k) for x in delta.T)))
    if not eligible:
        return {}
    totals = np.stack(stats, axis=1).astype(float)

    def difference(summary):
        z = summary.reshape(-1, len(eligible), 2, 1 + delta.shape[1])
        require((z[..., 0] > 0).all(), "empty group after family resampling")
        mean = z[..., 1:] / z[..., :1]
        return mean[:, :, 0] - mean[:, :, 1]

    observed = difference(totals.sum(0))[0]
    rng = np.random.default_rng(38015)
    boot = np.empty((draws, *observed.shape))
    for i in range(0, draws, 64):
        m = min(64, draws - i)
        take = rng.integers(k, size=(m, k)) + k * np.arange(m)[:, None]
        weight = np.bincount(take.ravel(), minlength=m * k).reshape(m, k).astype(float)
        boot[i : i + m] = difference(weight @ totals)
    sd = boot.std(0, ddof=1)
    score = np.divide(abs(boot - observed), sd, out=np.zeros_like(boot), where=sd > 1e-14)
    radius = sd * np.quantile(score.max(1), 0.95, axis=0)
    bands = np.stack([observed, observed - radius, observed + radius], axis=-1)
    return dict(zip(eligible, bands.tolist(), strict=True))


def report(p, scans, channel, perturb):
    m = p.metrics
    names = m.names[:-1]
    ii, jj = names.index("scan"), names.index("bundle")
    cells = {}
    for name, use in scans.masks.items():
        if not use.any():
            continue
        cells[name] = dict(
            n=int(use.sum()),
            families=len(np.unique(p.family[use])),
            rr=m.rank[use, :-1, 0].mean(0).round(7).tolist(),
            nll=m.risk[use, :, 0].mean(0).round(6).tolist(),
            changed=int((m.first[use, ii] != m.first[use, jj]).sum()),
            selector={key: float(np.mean(values[use])) for key, values in perturb.items()},
        )
    diff = np.stack([x[:, ii, 0] - x[:, jj, 0] for x in (m.rank, m.risk)], axis=1)
    return dict(
        arms=names,
        scans=int(scans.scans.sum()),
        represented=len(scans.owner),
        channel=channel.tolist(),
        metrics=["rr", "nll"],
        interactions=interactions(p.family, scans.masks, diff, p.draws),
        cells=cells,
    )


def run(role):
    ref = grade.context.reference(role)
    old_doc, old = audit.reopen(yield_reader_issue, role, yield_reissue.PINS[role], ref)
    doc, tape = audit.reopen(trial, role, PINS[role], ref)
    require(old_doc["fit"] == trial.PARENT and doc["primary"] == "scan - repeat", "wrong benchmark")
    p = grade.population(role, tape, ref)
    require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "changed labels")
    lexical = None
    if role == "historical":
        history = grade.live.inputs.load(ref["menu"])
        lexical = history.keys[history.selected()]
        x = history.values
    else:
        ions = rel_ions.load_receiver()
        menu = grade.old.rel_issue.load_receiver()
        require(menu.sha256 == ref["menu"] and np.array_equal(ions.owners, menu.owners), "different receiver")
        x = ions.values
    replay = {
        key: yield_reissue.positions(
            old.logits[old.arms.index(key)], tape.logits[tape.arms.index(key)], p.target, lexical
        )
        for key in ("repeat", "repeat_joint")
    }
    scans = conditions(x)
    require(
        len(p.target) == len(x)
        and scans.scans.sum() == doc["opportunity"]["scans"]
        and len(scans.owner) == doc["opportunity"]["represented"],
        "changed represented scan count",
    )
    channel, perturb = sensitivity(x, scans, read_selector(doc["fit"]))
    return dict(replay=replay, **report(p, scans, channel, perturb))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
