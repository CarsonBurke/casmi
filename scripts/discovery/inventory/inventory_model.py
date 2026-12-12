"""Estimate physical inventory weights from other precursor masses only."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.eval.transfer import checked
from scripts.discovery import inventory_sources as build
from scripts.discovery import observed_search
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = build.ROOT
PIN = "f0aa0362bf4f6e429537ebc9391737ef4e4e116a86780f5699e8767fc66bd2e2"
BG = {
    "np": (
        "4b9b9f7299cfc99676ee258844a5d1d7e27553b7bf45a82605253dafa4b5a177",
        "ec6071314ae5b27ee0b89df9dfd8375c7770a16a56b6d1b2804cd87dff28aec4",
    ),
    "annotated": (
        "b4326266e0ddeb1e74b5c02bf109528e32f8fa70aea2e17127b85e2cc07d3746",
        "dcb03681c2ec4ae8278167ef53b4f4fdb485f6326663396d1fc48db81377d7f6",
    ),
}
LO, HI = 120.0, 800.0
FOLDS = 5


def inventory():
    doc = read_receipt(ROOT / "inventory.json", PIN)
    require(doc["names"] == list(build.NAMES), "unknown sources")
    frame = (
        pl.read_parquet(checked(ROOT / "inventory.parquet", doc["payload"]))
        .filter(pl.col("mono").is_between(LO, HI))
        .sort("mono", "ik14")
    )
    flags = frame["flag"].to_numpy()[:, None] & (1 << np.arange(len(build.NAMES)))
    live = (flags > 0).sum(0) > 500
    member = flags[:, live] > 0
    ok = member.any(1)
    return frame.filter(pl.Series(ok)), member[ok], np.array(build.NAMES)[live].tolist()


def frequencies(member, bucket, tilt=None):
    """Equal stratum probability within every inventory."""
    value = member.astype(np.float64)
    if tilt is not None:
        value *= tilt[:, None]
    for b in (False, True):
        group = bucket == b
        total = value[group].sum(0)
        require((total > 0).all(), "unsupported popularity stratum")
        value[group] *= 0.5 / total
    return value


def background():
    grid = observed_search.catalogue()
    out = []
    for name, pins in BG.items():
        g, off = [
            np.load(checked(observed_search.CATALOGUE / f"strata_{k}_{name}.npy", pin), mmap_mode="r")
            for k, pin in zip(("group", "off"), pins, strict=True)
        ]
        mass = grid.mass[g]
        mask = (mass >= LO) & (mass <= HI)
        n = np.diff(off)[mask]
        out.append((mass[mask], n / n.sum()))
    return out


def split(mass):
    # The whole nominal bin, including every close isobar, is withheld together.
    key = np.rint(mass).astype(np.uint64)
    return ((key * np.uint64(0x9E3779B97F4A7C15)) >> 32).astype(np.int64) % FOLDS


def channel(mass, density):
    require((np.diff(mass) >= 0).all() and np.allclose(density.sum(0), 1.0), "invalid density")
    values = density.reshape(len(mass), -1)
    cdf = np.zeros((len(mass) + 1, values.shape[1]))
    np.cumsum(values, axis=0, out=cdf[1:])
    bins = split(mass)
    train = 1.0 - np.stack([values[bins == j].sum(0) for j in range(FOLDS)])
    return mass, cdf, train


@dataclass
class Instrument:
    data: list
    training: np.ndarray

    @classmethod
    def build(cls, mass, density, bg):
        data = [channel(mass, density), *(channel(m, d) for m, d in bg)]
        nominal = np.arange(int(LO), int(HI) + 1)
        count = np.ones(len(nominal))
        count[[0, -1]] = 0.5
        train = 1.0 - np.bincount(split(nominal), weights=count) / (HI - LO)
        return cls(data, np.column_stack([d[2] for d in data] + [train]))

    def likelihood(self, query):
        radius = query * 1e-5
        out = []
        for mass, cdf, _ in self.data:
            left = mass.searchsorted(query - radius)
            right = mass.searchsorted(query + radius, side="right")
            out.append((cdf[right] - cdf[left]) / (2 * radius[:, None]))
        return np.column_stack([*out, np.full(len(query), 1 / (HI - LO))])


def estimate(lik, fold, training, omit=-1):
    """EM for each omitted mass fold, undoing the conditional selection in fitted proportions."""
    keep = np.arange(lik.shape[1]) != omit
    prior = np.r_[np.ones(lik.shape[1] - 3) * 0.5, 1.0, 1.0, 0.25] * keep
    fixed = prior / prior.sum()
    conditional = fixed[None, :] * training
    conditional /= conditional.sum(1, keepdims=True)
    use = (fold[:, None] != np.arange(len(training))).astype(float)
    w = conditional
    for _ in range(64):
        coef = w / training
        denom = lik @ coef.T
        count = ((use / denom).T @ lik) * coef
        nxt = (count + prior) / (count.sum(1, keepdims=True) + prior.sum())
        error = np.max(np.abs(nxt - w))
        w = nxt
        if error < 1e-8:
            break
    pi = w / training
    pi /= pi.sum(1, keepdims=True)
    return pi, fixed


def identify(mass, density):
    cells = np.rint((mass - LO) * 100).astype(np.int32)
    p = np.stack([np.bincount(cells, weights=v) for v in density.T]).T
    root = np.sqrt(p)
    overlap = root.T @ root
    np.fill_diagonal(overlap, 0)
    center = p.mean(axis=1, keepdims=True)
    v = (p - center) / np.sqrt(np.maximum(center, 1.0e-30))
    eigen = np.linalg.eigvalsh(v.T @ v)
    a, b = np.unravel_index(overlap.argmax(), overlap.shape)
    return dict(
        singular=np.sqrt(np.maximum(0, eigen)).tolist(),
        closest=[int(a), int(b)],
        hellinger=float(np.sqrt(max(0, 1 - overlap[a, b]))),
        bound132=float(0.5 * overlap[a, b] ** 132),
    )
