"""Aggregate in-scan product availability on already issued public development tapes."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_product_power_opportunity_20261212")


@dataclass(frozen=True)
class Query:
    target: np.ndarray
    groups: np.ndarray
    original: np.ndarray
    prices: dict[str, np.ndarray]
    strata: dict[str, np.ndarray]
    physical: object
    secondary: object
    pin: str


def supplied():
    from scripts.discovery import cross_formula_grade as frozen
    from scripts.discovery import ion_bridge, ion_two_cut

    role = "receiver"
    ref = frozen.grade.context.reference(role)
    pin = frozen.PINS[role]
    _, tape = frozen.audit.reopen(frozen.trial, role, pin, ref)
    _, hazard = frozen.audit.reopen(frozen.audit.ion_hazard_issue, role, frozen.audit.HAZARD[role], ref)
    menu = frozen.grade.old.rel_issue.load_receiver()
    labels = frozen.grade.old.rel_issue_grade.attach(menu)
    base = frozen.grade.old.cleavage_base.load(role)
    require(
        labels.sha256 == ref["labels"]
        and data.sha(labels.target) == ref["target"]
        and data.sha(labels.family) == ref["family"]
        and base.menu == menu.sha256 == ref["menu"]
        and base.sha256 == ref["offsets"],
        "changed supplied conditions",
    )
    bank = menu.bits.bank
    truth = frozen.reader.rel_bank.sids(bank, frozen.reader.catalogue_replay.answers(bank))
    hit = labels.target < menu.sid.shape[1]
    require(
        np.array_equal(truth[hit], menu.sid[np.flatnonzero(hit), labels.target[hit]]), "wrong physical IDs"
    )
    fit = frozen.fit_routes_target.load(frozen.trial.TRAIN.TARGET)
    require(fit.menu == frozen.trial.TRAIN.MENU, "changed FIT assignment")
    menu_fit = frozen.route_training.extras(fit.menu, ("sid", "groups"))
    counts, _ = frozen.exposure(truth, menu_fit["sid"], menu_fit["groups"], fit.target)
    clean = ~np.logical_or.reduce([x > 0 for x in counts.values()])
    del menu_fit, fit
    physical = ion_bridge.load(role)
    second = ion_two_cut.load(role, physical)
    require(
        physical.sha256 == ref["physical"]["bridge"]
        and physical.menu == menu.sha256
        and second.bridge == physical.sha256
        and np.array_equal(menu.sid, physical.sid[physical.index]),
        "wrong physical slot",
    )
    prices = dict(
        seed=base.joint,
        hazard=hazard.logits[hazard.arms.index("environment_joint")],
        cross=tape.logits[tape.arms.index("cross_joint")],
    )
    original = np.arange(menu.sid.size).reshape(menu.sid.shape)
    return Query(
        labels.target,
        np.where(menu.sid < 0, -1, 0),
        original,
        prices,
        dict(clean=clean),
        physical,
        second,
        pin,
    )


def raw(role):
    from scripts.discovery import observed_cross_grade as frozen
    from scripts.discovery import observed_cross_scale as pins
    from scripts.discovery import observed_physical_resolve, observed_two_channel

    require(role in ("prospective", "history"), "unsupported exposed role")
    run = frozen.event.trial(frozen.cross.TRIAL)
    prices, menus, doc = frozen.direct.prices(run, pins.FIT, pins.PIN)
    path = frozen.event.ROOT / "yield_reader_issue" / f"{role}_grade.json"
    require(data.digest(path) == frozen.previous.CONTROL[role], "changed repeated grade")
    old = json.loads(path.read_bytes())
    bank, layout, z, original = frozen.rank.open_all(role, *frozen.judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(owner == old["owners"] == doc["reports"][role]["owners"], "different physical roster")
    labels = frozen.judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        old["pin"] == frozen.previous.PARENT
        and old["family"] == data.sha(labels.family)
        and old["truth"] == data.sha(labels.truth_key),
        "different grading authority",
    )
    menu = menus[role]["products"]
    target = frozen.ladder.target_slots(menu, labels)
    prices = prices[role]["products"]
    physical = observed_physical_resolve.load(role)["products"]
    second = observed_two_channel.load(role, "products", bridge=physical)
    original = np.full(menu.sid.size, -1, np.int64)
    good = physical.position >= 0
    original[physical.position[good]] = np.flatnonzero(good)
    live = menu.sid >= 0
    original = original.reshape(menu.sid.shape)
    require(
        np.array_equal(live, original >= 0)
        and live.sum() == good.sum()
        and np.array_equal(physical.sid[physical.index.ravel()[original[live]]], menu.sid[live])
        and np.array_equal(menu.groups, physical.source.groups),
        "broken physical projection",
    )
    return Query(
        target,
        menu.groups,
        original,
        dict(seed=menu.scores, hazard=prices["hazard"], cross=prices["cross"]),
        {},
        physical,
        second,
        pins.PIN,
    )


def incidence(slots, offsets, hits, width):
    """One Boolean per physical peak, with a second arm at a fixed 5 mDa residual."""
    slots = np.asarray(slots, np.int64)
    start = offsets[slots].astype(np.int64)
    count = offsets[slots + 1] - start
    row = np.repeat(np.arange(len(slots)), count)
    index = start[row] + np.arange(len(row)) - (count.cumsum() - count)[row]
    fields = hits[index]
    peak = fields[:, 0]
    error = fields[:, 4].astype(np.int32) + 256 * fields[:, 5].astype(np.int32)
    keep = np.minimum(error, 65536 - error) <= 500
    broad = np.zeros((len(slots), width), bool)
    narrow = np.zeros_like(broad)
    broad[row, peak] = True
    narrow[row[keep], peak[keep]] = True
    return broad, narrow


class Acquisition:
    def __init__(self, values):
        live = values[:, :, 0] > 0
        self.n = len(values)
        self.product = live & (values[:, :, 1] > 1)
        self.ix, self.p = np.nonzero(self.product)
        self.scan_count = values[:, :, 9].max(1).astype(np.int64)
        scan = values[self.ix, self.p, 5].astype(np.int64)
        require(
            (self.scan_count > 0).all() and (scan >= 0).all() and (scan < self.scan_count[self.ix]).all(),
            "bad acquisition ordinals",
        )
        starts = np.r_[0, self.scan_count.cumsum()]
        self.owner = np.repeat(np.arange(self.n), self.scan_count)
        self.key = starts[self.ix] + scan
        self.power = values[self.ix, self.p, 3].astype(float)
        require((self.power > 0).all() and np.isfinite(self.power).all(), "bad power")
        self.available = self.sum_owner(self.peak_sum(self.power))
        total = np.sum(np.where(live, values[:, :, 3], 0), axis=1) / self.scan_count
        require((total <= 1.0001).all(), "invalid acquisition fraction")
        self.selected = total

    def peak_sum(self, amount):
        return np.bincount(self.key, weights=amount, minlength=len(self.owner))

    def sum_owner(self, counts):
        return np.bincount(self.owner, weights=counts, minlength=self.n)

    def summary(self, mask):
        valid = mask[self.ix, self.p]
        m = self.peak_sum(valid.astype(float))
        powers = self.peak_sum(valid * self.power)
        root = np.sqrt(self.power) * valid
        z = self.peak_sum(root)
        # Maximum sqrt(m) times gain in log score if the power vector were known.
        kl = self.peak_sum(root * np.log(root.clip(min=1e-35))) / z.clip(min=1e-35)
        kl += np.log((m / z.clip(min=1e-35)).clip(min=1e-35))
        kl = np.where(m >= 2, np.sqrt(m) * kl, 0)
        rows = self.sum_owner
        out = dict(products=rows(m), oracle=rows(kl) / np.sqrt(self.scan_count))
        for k in (1, 2, 3):
            active = m >= k
            out[f"owners{k}"] = rows(active) > 0
            out[f"scans{k}"] = rows(active)
            out[f"power{k}"] = rows(powers * active)
        return out


def contrast(x, chosen):
    width = x.groups.shape[1]
    hit = x.target < width
    target = np.where(hit, x.target, 0)
    own = x.groups[np.arange(len(hit)), target]
    rival = (x.groups == own[:, None]) & (np.arange(width) != target[:, None]) & hit[:, None]
    q = np.flatnonzero(rival.any(1))
    require(len(q) and (own[hit] >= 0).all(), "missing target group")
    a = target[q]
    b = np.where(rival[q], x.prices[chosen][q], -np.inf).argmax(1)
    select = np.column_stack((x.original[q, a], x.original[q, b]))
    row = select // x.physical.index.shape[1]
    require((select >= 0).all() and np.array_equal(row[:, 0], row[:, 1]), "different acquisition")
    spectra = Acquisition(x.physical.values[row[:, 0]])
    size = spectra.product.shape[1]
    first = incidence(select.ravel(), x.physical.hit_off, x.physical.hits, size)
    second = incidence(select.ravel(), x.secondary.off, x.secondary.hits, size)
    prior = {}
    for k, z in x.prices.items():
        d = z[q, a] - z[q, b]
        require(np.isfinite(d).all(), "nonfinite margin")
        prior[k] = (d > 0) | ((d == 0) & (a < b))
    all_pairs = np.ones(len(q), bool)
    masks = dict(all=all_pairs, **{k: v[q] for k, v in x.strata.items()})
    masks.update({k + "_wrong": v & ~prior["cross"] for k, v in masks.items()})
    info = dict(owners=len(hit), offered=int(hit.sum()), rivals=len(q), strata={})
    for k, use in masks.items():
        info["strata"][k] = dict(
            pairs=int(use.sum()),
            scans=int(spectra.scan_count[use].sum()),
            product_power=float(spectra.available[use].sum()),
            selected_power=float(spectra.selected[use] @ spectra.scan_count[use]),
            wins={key: int(w[use].sum()) for key, w in prior.items()},
        )
    for j, suffix in enumerate(("", "_5mDa")):
        for name, raw_support in (("one", first[j]), ("both", first[j] | second[j])):
            truth, other = raw_support.reshape(len(q), 2, size).transpose(1, 0, 2) & spectra.product
            same = (truth == other).all(1)
            more = truth.sum(1) > other.sum(1)
            shared = truth & other
            stats = {k: spectra.summary(v) for k, v in dict(truth=truth, rival=other, common=shared).items()}
            for label, use in masks.items():
                section = info["strata"][label][name + suffix] = {}
                for role, rows in stats.items():
                    section[role] = {k: float(v[use].sum()) for k, v in rows.items()}
                cells = dict(
                    same=same,
                    same2=same & stats["common"]["owners2"],
                    common2=stats["common"]["owners2"],
                    more=more,
                    tied=truth.sum(1) == other.sum(1),
                )
                for cell, mask in cells.items():
                    sel = use & mask
                    section[cell] = dict(
                        pairs=int(sel.sum()), **{k: int(w[sel].sum()) for k, w in prior.items()}
                    )
    return info


def run(role):
    x = supplied() if role == "receiver" else raw(role)
    return dict(
        role=role,
        pin=x.pin,
        code=data.digest(__file__),
        by_cross=contrast(x, "cross"),
        by_seed=contrast(x, "seed"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("receiver", "history", "prospective"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = run(args.role)
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{args.role}.json"
    with path.open("x") as target:
        json.dump(report, target, allow_nan=False)
    print(path, data.digest(path), path.stat().st_size, usage.process(), scope.report())
