"""Frozen score geometry for the old and new chemistry on identical physical offers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import observed_cross as cross
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_transfer as transfer
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_cross_scale_20261212")
FIT = "c3980ac332dbd057a8b6e09cf2a4adae3b60419fb7ad9d55ee28149f5ed3ca25"
PIN = "74bbc4e5e32483a196d05f5e141e7ceb2807decf4398b4da8446b1c396ed87cd"
OLD = ("restricted", "repeat")
DIRECT = ("half", "double", "population", "owner")
LEVELS = ("pooled", "formula_scale", "within_scale", "local", "direction", "formula", "within", "anchor")
ATTRIBUTION = (
    ("scale", "local", "direction"),
    ("direction", "direction", "local"),
    ("formula", "formula", "within"),
    ("within", "within", "formula"),
)


@dataclass(frozen=True)
class Segments:
    """Nonempty contiguous segments with uncoupled normalization."""

    starts: np.ndarray
    length: np.ndarray
    index: np.ndarray

    @classmethod
    def make(cls, starts, n):
        count = np.diff(np.r_[starts, n])
        require(n > 0 and starts[0] == 0 and np.all(count > 0), "invalid segment offsets")
        return cls(starts, count, np.repeat(np.arange(len(count)), count))

    def mean(self, x):
        return np.add.reduceat(x, self.starts) / self.length

    def center(self, x):
        return x - self.mean(x)[self.index]

    def total(self, x):
        return np.logaddexp.reduceat(x, self.starts)


class Geometry:
    """Column order is arbitrary. A group can appear under multiple owners."""

    def __init__(self, groups, base):
        require(
            base.ndim == 2
            and groups.shape == base.shape
            and base.dtype == np.float64
            and groups.dtype.kind == "i"
            and (groups >= -1).all()
            and (groups >= 0).any()
            and np.isfinite(base).all()
            and not base[groups < 0].any(),
            "invalid physical projection",
        )
        row, col, starts = transfer._groups(groups)
        self.cells = row, col
        self.structure = Segments.make(starts, len(row))
        self.formula = Segments.make(np.flatnonzero(np.r_[True, np.diff(row[starts]) != 0]), len(starts))
        self.owner = Segments.make(starts[self.formula.starts], len(row))
        self.owners = row[self.owner.starts]
        self.shape = base.shape
        self.base = base[row, col]
        self.mass = self.structure.total(self.base)

    def recover(self, x):
        result = np.zeros(self.shape)
        result[self.cells] = x
        return result

    def response(self, price):
        value = price[self.cells]
        dx = value - self.base
        return dx, self.structure.total(value) - self.mass

    def compose(self, formula, within, partition):
        """The first vector controls only group probabilities, the second only isomer odds."""
        q = self.base + within
        m = self.mass + formula
        conditional = q - self.structure.total(q)[self.structure.index]
        jump = m + (partition - self.formula.total(m))[self.formula.index]
        result = conditional + jump[self.structure.index]
        require(
            np.allclose(self.structure.total(result), jump, atol=1e-10, rtol=0)
            and np.allclose(self.owner.total(result), partition, atol=1e-10, rtol=0),
            "altered denominator or inter-formula mass",
        )
        return self.recover(result)


def transform(segments, original, changed):
    """Positive RMS matching on logit differences. Constants carry no direction."""
    first, second = segments.center(original), segments.center(changed)
    a = np.sqrt(segments.mean(first**2))
    b = np.sqrt(segments.mean(second**2))
    # Avoid interpreting fp64 summation residuals on a constant vector.
    varying = segments.length > 1
    old = (a > 1e-12) & varying
    new = (b > 1e-12) & varying
    both = old & new
    scale = np.divide(b, a, where=old, out=np.ones_like(a))
    inverse = np.divide(a, b, where=both, out=np.ones_like(a))
    pooled = np.sqrt(b[old] @ b[old] / (a[old] @ a[old])) if old.any() else 1.0
    local = first * scale[segments.index]
    # A new contrast emerging from zero is directional. A disappearing
    # contrast is fully attributable to magnitude, preserving the old direction here.
    direction = np.where(new[segments.index], second * inverse[segments.index], first)
    cosine = segments.mean(first * second)[both] / (a[both] * b[both])
    quantiles = (0.1, 0.5, 0.9)
    summary = dict(
        axes=int(varying.sum()),
        both=int(both.sum()),
        emerged=int((~old & new).sum()),
        vanished=int((old & ~new).sum()),
        ratio=float(pooled),
        ratios=np.quantile(scale[both], quantiles).tolist() if both.any() else [],
        cosine=np.quantile(cosine, quantiles).tolist() if both.any() else [],
        opposite=int((cosine < 0).sum()),
    )
    return dict(
        original=first, changed=second, local=local, direction=direction, pooled=first * pooled
    ), summary


def scale(geometry, old, new):
    """Return diagnostic controls in original physical order, anchored to old logZ."""
    g = geometry
    before, first = g.response(old)
    after, last = g.response(new)
    total = g.owner.total(old[g.cells])
    h, all_stats = transform(g.owner, before, after)
    s, within_stats = transform(g.structure, before, after)
    f, between_stats = transform(g.formula, first, last)

    def raw(d):
        value = g.base + d
        return g.recover(value + (total - g.owner.total(value))[g.owner.index])

    def grouped(a, b):
        return g.compose(f[a], s[b], total)

    output = dict(
        half=raw(0.5 * before),
        double=raw(2 * before),
        population=raw(h["pooled"]),
        owner=raw(h["local"]),
        pooled=grouped("pooled", "pooled"),
        formula_scale=grouped("local", "original"),
        within_scale=grouped("original", "local"),
        local=grouped("local", "local"),
        direction=grouped("direction", "direction"),
        formula=grouped("changed", "original"),
        within=grouped("original", "changed"),
        anchor=grouped("changed", "changed"),
    )
    require(
        tuple(output) == (*DIRECT, *LEVELS)
        and np.allclose(grouped("original", "original"), old, rtol=0, atol=1e-10)
        and np.allclose(output["anchor"], raw(after), rtol=0, atol=1e-10),
        "mismatched owner reference",
    )
    return output, dict(whole=all_stats, conditional=within_stats, formula=between_stats)


def pairs():
    comparisons = []
    for old in OLD:
        comparisons.append(("cross", old))
        for name in (*DIRECT, *LEVELS[:-1]):
            key = old + "_" + name
            comparisons.extend(((key, old), ("cross", key)))
        for effect, _, _ in ATTRIBUTION:
            key = old + "_attribution_" + effect
            comparisons.append((key + "_after", key + "_before"))
    require(len(comparisons) == len(set(comparisons)) == 54, "incomplete scale contrasts")
    return comparisons


def project():
    run = event.trial(cross.TRIAL)
    effects, doc = direct.load(run, FIT, PIN)
    menus, original = event.products.menus()
    reports, result = {}, {}
    for role in event.ROLES:
        menu = menus[role]["products"]
        rep = doc["reports"][role]
        require(
            rep["owners"] == original["reports"][role]["owners"]
            and data.sha(menu.sid) == rep["rows"]["products"]
            and np.array_equal(menu.sid >= 0, menu.groups >= 0)
            and event.arms(run) == cross.MODELS,
            "wrong products projection",
        )
        delta = effects[role]["products"]
        event.physical.validate(delta, menu.sid >= 0)
        scores = {a: menu.scores + delta[cross.MODELS.index(a)] for a in (*OLD, "cross")}
        geometry = Geometry(menu.groups, menu.scores)
        table = {}
        for old in OLD:
            controls, table[old] = scale(geometry, scores[old], scores["cross"])
            scores.update({old + "_" + name: value for name, value in controls.items()})
        result[role] = menu, scores
        reports[role] = dict(
            owners=rep["owners"],
            addresses={k: data.sha(getattr(menu, k)) for k in ("sid", "positions", "groups", "scores")},
            hashes={k: data.sha(v) for k, v in scores.items()},
            geometry=table,
        )
    proof = dict(
        schema="observed.cross.scale.v1",
        issuer=data.digest(__file__),
        sources={m.__name__: data.digest(m.__file__) for m in (cross, event, direct, transfer, data)},
        fit=FIT,
        tape=PIN,
        products=event.products.PRODUCTS,
        reports=reports,
        contrasts=[list(p) for p in pairs()],
        allow_promotion=False,
    )
    return result, proof


def load(pin):
    path = ROOT / "receipt.json"
    require(
        ROOT.resolve() == ROOT.absolute() and not path.is_symlink() and data.digest(path) == pin,
        "wrong response issue",
    )
    result, proof = project()
    require(json.loads(path.read_bytes())["binding"] == proof, "changed score or physical support")
    return result, proof


if __name__ == "__main__":
    with usage.Scope() as scope:
        _, binding = project()
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "receipt.json"
    with path.open("x") as stream:
        json.dump(
            dict(binding=binding, usage=usage.process(), scope=scope.report()),
            stream,
            indent=2,
            allow_nan=False,
        )
    print("issued", data.digest(path), usage.process(), scope.report())
    for name, report in binding["reports"].items():
        print(name, report["geometry"])
