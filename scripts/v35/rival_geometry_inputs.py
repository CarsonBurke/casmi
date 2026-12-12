"""Read only measured scores, candidate structures, proposal routes and endpoint flags."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery.choice_observations import TARGET
from scripts.v34 import nomination, nomination_bias_features, nomination_grid, slate_prior
from scripts.v34 import slate_inputs as grid
from scripts.v34 import slate_judge_tapes as binding
from scripts.v34 import slate_physics as physical
from scripts.v35 import slates

FIT_SHA = "6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c"


@dataclass(frozen=True)
class Menu:
    """One score row per acquisition. Columns index the corresponding cell of t."""

    score: np.ndarray
    group: np.ndarray
    t: np.ndarray
    domain: np.ndarray
    charge: np.ndarray
    fields: dict[str, np.ndarray]
    condition: np.ndarray | None = None
    cluster: np.ndarray | None = None

    def check(self):
        n, k = self.score.shape
        require(
            self.t.shape[1:] == (k, k)
            and self.charge.shape == self.domain.shape == self.group.shape == (n,)
            and np.array_equal(np.unique(self.group), np.arange(len(self.t)))
            and all(x.shape == (len(self.t), k) for x in self.fields.values()),
            "bad cell axes",
        )
        legal = np.diagonal(self.t, axis1=1, axis2=2) == 1
        require(
            np.array_equal(legal[self.group], np.isfinite(self.score))
            and np.isneginf(self.score[~legal[self.group]]).all()
            and np.array_equal(self.t, self.t.swapaxes(1, 2))
            and ((self.t >= 0) & (self.t <= 1)).all()
            and (legal.sum(1) >= 4).all(),
            "bad chemistry or score mapping",
        )


def _dense(group, column, raw, shape):
    require(
        group.shape == column.shape == raw.shape
        and np.isfinite(raw).all()
        and np.unique(group * shape[1] + column).size == len(group),
        "duplicate or nonfinite score",
    )
    score = np.full(shape, -np.inf)
    score[group, column] = np.rint(raw.astype(float) * 1000) / 1000
    return score


def _conditions(measured, counts):
    ce = measured("ce").astype(float)
    recorded = np.isfinite(ce) & (ce > 0)
    energy = np.where(recorded, ce, 0).sum(1) / np.maximum(recorded.sum(1), 1)
    adduct = measured("adduct_id").astype(np.int64)
    mz = measured("precursor_mz").astype(float)
    require(np.isfinite(mz).all() and (mz > 0).all(), "invalid recorded precursor")
    return np.column_stack((adduct, np.log(mz), energy, counts))


def fit():
    p, ids, rows = nomination.roster()
    data = nomination_grid.load(FIT_SHA)
    start, candidate = nomination.nomination_grid(p)
    require(
        np.array_equal(start, data["start"]) and np.array_equal(candidate, data["candidate"]),
        "fit column order",
    )
    width = np.diff(start)
    multi = width >= 4
    mask = np.repeat(multi, width)
    c = (multi.cumsum() - 1)[candidate[mask]]
    selected = p.filter(multi[::2])
    cell = np.repeat(selected["cell"].to_numpy(), 2)
    _, group = np.unique(cell, return_inverse=True)
    w = width[multi]
    k = int(w.max())
    q = np.repeat(np.arange(len(w)), w)
    col = np.arange(len(c)) - np.repeat(w.cumsum() - w, w)
    identity = col[q == c]
    require(
        len(w) == 13730
        and len(c) == 112684
        and np.array_equal(multi[::2], multi[1::2])
        and np.array_equal(identity[c], col)
        and np.array_equal(group[c], group[q]),
        "unbalanced fit slate",
    )
    fp, _ = nomination_bias_features._structures(selected, rows[multi])
    bits = np.bitwise_count(fp).sum(axis=1)
    t = np.zeros((group.max() + 1, k, k))
    for a in range(0, len(c), 8192):
        left, right = q[a : a + 8192], c[a : a + 8192]
        hits = np.bitwise_count(fp[left] & fp[right]).sum(axis=1)
        t[group[left], identity[left], identity[right]] = hits / (bits[left] + bits[right] - hits)
    require(
        np.array_equal(
            t[group, identity, identity[np.arange(len(w)) ^ 1]],
            np.repeat(selected["similarity"].to_numpy(), 2),
        ),
        "wrong candidate fingerprint",
    )
    score = _dense(q, col, data["global"][mask, 0], (len(w), k))
    receipt = physical.receipt(nomination_grid.ROOT, FIT_SHA)

    def measured(name):
        arr = np.load(nomination.SPECTRA / (name + ".npy"), mmap_mode="r", allow_pickle=False)[ids]
        require(
            slate_prior.sha(arr[np.argsort(ids)].tobytes()) == receipt["spectra"][name], "changed condition"
        )
        return arr[multi]

    condition = _conditions(measured, np.diff(data["ion_off"])[start[:-1]][multi])
    menu = Menu(
        score,
        group,
        t,
        measured("domain_id").astype(np.int64),
        measured("charge").astype(np.int64),
        {},
        condition,
        np.repeat(selected["component"].to_numpy(), 2),
    )
    menu.check()
    return menu


def _direct_similarity(width, digest):
    k = width.max()
    t = np.zeros((len(width), k, k))
    with np.load(checked(TARGET, slate_prior.OBSERVATIONS), allow_pickle=False) as f:
        a, b = f["intersection"], f["union"]
        require(
            f["slots"].item() == digest
            and len(a) == len(b) == int(width @ (width - 1) // 2)
            and ((b > 0) & (a <= b)).all(),
            "different pair geometry",
        )
        inverse = f["direct"][:, 0]
    require(len(inverse) == width.sum() and np.isfinite(inverse).all(), "wrong inverse rows")
    idx = 0
    for owner, n in enumerate(width):
        left, right = np.triu_indices(n, 1)
        end = idx + len(left)
        t[owner, left, right] = t[owner, right, left] = a[idx:end].astype(float) / b[idx:end]
        np.fill_diagonal(t[owner, :n, :n], 1)
        idx = end
    return t, inverse


def endpoint():
    """No owner flags or answer fields are accessed."""
    meta = json.loads(checked(grid.ROOT / "ancestry.json", binding.ANCESTRY).read_bytes())
    require(
        meta["projection"] == slates.PROJECTION
        and meta["forward"] == physical.FORWARD
        and not meta["allow_promotion"],
        "unbound candidate flags",
    )
    with np.load(checked(grid.ROOT / "masks.npz", meta["masks"]), allow_pickle=False) as f:
        names = ("forward_endpoint", "forward_endpoint_formula", "response_endpoint_skeleton")
        flags = {name: f[name] for name in names}
    require(
        all(x.shape == (slates.SLOTS,) and x.dtype == bool for x in flags.values()), "wrong eligibility masks"
    )
    return flags


def direct():
    meta, d = binding.projection(slates.PROJECTION)
    prior = slate_prior.load(binding.PRIOR)
    for name in ("owner", "start", "generated", "formula_id"):
        require(np.array_equal(d[name], prior[name]), "wrong proposal mapping")
    width = np.diff(np.r_[d["start"], len(d["owner"])])
    k = int(width.max())
    t, inverse = _direct_similarity(width, meta["slots"])

    data = slates.transfer()
    slot = np.empty(len(d["slot_instance"]), np.int64)
    slot[d["slot_instance"]] = np.repeat(np.arange(len(d["owner"])), np.diff(d["slot_off"]))
    scan = d["scan_ids"]
    group = d["scan_owner"]
    require(
        np.array_equal(group[scan], d["owner"][slot])
        and np.array_equal(d["rows"], d["mol_rows"][slot])
        and np.array_equal(np.diff(data["start"]), width[group]),
        "wrong scan/slot binding",
    )
    loc = np.arange(len(d["owner"])) - d["start"][d["owner"]]
    score = _dense(scan, loc[slot], data["global"][:, 0], (len(group), k))
    fields = {}
    for name, v in dict(
        **endpoint(),
        generated=d["generated"],
        formula=d["formula_id"],
        inverse=inverse,
        direct=prior["direct"],
        route=prior["channel"],
    ).items():
        x = np.zeros((len(width), k), v.dtype)
        x[d["owner"], loc] = v
        fields[name] = x

    source = physical.receipt(grid.TRANSFER, grid.TRANSFER_SHA)

    def measured(name):
        f = "spectra/" + name + ".npy"
        return np.load(checked(grid.TRANSFER / f, source["files"][f]), allow_pickle=False)

    charge = measured("charge").astype(np.int64)
    corrected = physical.receipt(slates.domains.ROOT, slates.PHYSICS)
    condition = _conditions(measured, np.diff(data["ion_off"])[data["start"][:-1]])
    menu = Menu(score, group, t, np.array(corrected["domain_id"], np.int64), charge, fields, condition, group)
    menu.check()
    return menu
