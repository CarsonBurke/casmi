"""Density contrasts inside an origin, with doubly held Direct base scores."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl

from casmi.eval.replay import require
from scripts.discovery import choice_model, density_grade, origin_tilt

TERMS = ("lift", "prior", "native")
SOURCES = ("route", "nomination")


@dataclass(frozen=True)
class Design:
    origins: dict[str, np.ndarray]
    x: dict[str, np.ndarray]
    valid: np.ndarray


def canonical_route(slots, primary, search):
    """36301 groups a canonical key by all primary aliases, before scoring.

    slots includes only retained keys. primary includes every primary alias.
    A key with a catalogue alias remains a catalogue key even if its chosen
    spelling came from the generator. Unmatched writer-only keys are generated.
    """
    require(
        slots.columns == ["uid", "mk"]
        and primary.columns == ["uid", "mk", "is_c3"]
        and not any(slots.null_count().row(0))
        and not slots.is_duplicated().any()
        and not any(primary.null_count().row(0))
        and set(primary["is_c3"].unique()) <= {0, 1},
        "invalid primary routing",
    )
    source = (
        primary.join(slots, on=["uid", "mk"], how="semi")
        .group_by("uid", "mk")
        .agg(generated=pl.col("is_c3").min().cast(pl.Boolean))
    )
    joined = slots.join(source, on=["uid", "mk"], how="left", maintain_order="left", validate="1:1")
    require(np.array_equal(joined["generated"].is_not_null(), search), "primary coverage mismatch")
    return joined["generated"].fill_null(True).to_numpy()


def _index(owner, origin):
    require(
        owner.shape == origin.shape
        and owner.ndim == 1
        and owner.dtype.kind in "iu"
        and len(owner)
        and owner[0] == 0
        and (np.diff(owner.astype(np.int64)) >= 0).all()
        and owner[-1] < len(owner)
        and origin.dtype.kind in "biu"
        and np.isin(origin, [0, 1, 2]).all(),
        "invalid grouping",
    )
    return owner.astype(np.int64) * 3 + origin


def grouped_features(owner, origin, valid, value, token):
    """Center before either nonlinearity so no other origin sets the reference."""
    ix = _index(owner, origin)
    require(
        value.shape == token.shape == valid.shape == owner.shape
        and valid.dtype == bool
        and np.isfinite(value[valid]).all()
        and np.isfinite(token[valid]).all(),
        "bad likelihood axes",
    )
    z = np.column_stack([value[valid], token[valid]])
    best = np.full((int(ix.max()) + 1, 2), -np.inf)
    np.maximum.at(best, ix[valid], z)
    x = np.zeros((len(owner), 2))
    x[valid] = 0.5 * np.arcsinh(z - best[ix[valid]])
    require(np.isfinite(x).all(), "unrepresentable likelihood feature")
    return x


def design(menu, tape, generated):
    """Read only fixed numeric observations from the authenticated density tape."""
    owner, start = menu.owner, menu.start
    n = len(owner)
    direct = menu.x["direct"]
    require(
        start.ndim == 1
        and len(start)
        and start[0] == 0
        and start[-1] < n
        and (start[1:] > start[:-1]).all()
        and np.array_equal(owner, np.repeat(np.arange(len(start)), np.diff(np.r_[start, n])))
        and direct.shape == (n, 16)
        and np.isfinite(direct).all()
        and menu.outside["direct"].shape == (len(start), 3)
        and np.isfinite(menu.outside["direct"]).all()
        and menu.fallback.shape == (n,)
        and not np.isinf(menu.fallback).any()
        and np.isin(direct[:, [2, 4]], [0, 1]).all()
        and (direct[:, 2] + direct[:, 4] <= 1).all()
        and generated.shape == (n,)
        and generated.dtype == bool
        and generated[direct[:, 2] == 1].all(),
        "incompatible Direct inputs",
    )
    supported, raw = density_grade.observed(tape, n)
    valid = supported & np.isnan(menu.fallback)
    origins = dict(route=generated.astype(int), nomination=(2 * direct[:, 2] + direct[:, 4]).astype(int))
    length = np.maximum(tape["length"], 1)
    x = {}
    for source, origin in origins.items():
        for name in TERMS:
            values = raw["native_lift" if name == "lift" else name]
            x[f"{source}_{name}"] = grouped_features(owner, origin, valid, values, values / length)
    return Design(origins, x, valid)


def _partition(family, axis, active, label):
    held = active & (axis == label)
    train = active & ~np.isin(family, family[held])
    require(held.any() and train.any() and not (held & train).any(), "empty partition")
    counts = dict(train=int(train.sum()), test=int(held.sum()), purged=int((active & ~held & ~train).sum()))
    return train, held, counts


def _starts(count, mask):
    local = count[mask]
    return local.cumsum() - local


def _direct(menu, mask, beta):
    width = menu.x["direct"].shape[1]
    z = menu.x["direct"][mask] @ beta[:width]
    fallback = menu.fallback[mask]
    return np.where(np.isfinite(fallback), fallback, z)


def nest(menu, truth, family, inner, axis, active, d, historical=None):
    """Recompute all inner Direct fits after the outer family exclusions.

    historical is the signed outer Direct coefficient archive in real grading.
    For fixtures it can be omitted. Every selected score comes from a fit
    excluding the owner, its merged family, and the entire outer receiving set.
    """
    owner = menu.owner
    count = np.diff(np.r_[menu.start, len(owner)])
    require(
        active.dtype == bool
        and active.shape == family.shape == inner.shape == axis.shape == menu.start.shape
        and active.any()
        and not np.isin(family[~active], family[active]).any()
        and truth.shape == owner.shape
        and truth.dtype == bool
        and (np.add.reduceat(truth.astype(int), menu.start) <= 1).all(),
        "invalid training roles or target",
    )
    labels = np.unique(axis[active])
    require(historical is None or set(historical) == set(map(str, labels)), "outer archive axis")
    # The cache lives only for this call. Distinct outer/inner combinations
    # that leave the exact same training set can reuse the same base fit.
    cache = {}

    def base_fit(train):
        key = train.tobytes()
        if key not in cache:
            use = train[owner]
            cache[key] = choice_model.fit(
                menu.x["direct"][use], menu.outside["direct"][train], _starts(count, train), truth[use]
            )
        return cache[key]

    scores = {k: np.where(active[owner], np.nan, 0.0) for k in ("direct", *d.x)}
    details = {}
    for label in labels:
        train, held, outer = _partition(family, axis, active, label)
        train_key, held_key = train[owner], held[owner]
        beta = base_fit(train)
        if historical is not None:
            locked = historical[str(label)]
            fixed = np.asarray(locked["weights"]["direct"])
            require(
                all(locked[k] == value for k, value in outer.items())
                and fixed.shape == beta.shape
                and np.allclose(beta, fixed, rtol=0, atol=1e-7),
                "outer Direct fit mismatch",
            )
            beta = fixed
        held_base = _direct(menu, held_key, beta)
        scores["direct"][held_key] = held_base
        # Only fill inner receiving slots. Refuse a missing or duplicated score.
        offsets = np.full(len(owner), np.nan)
        inner_counts = {}
        for fold in np.unique(inner[train]):
            fit, sub, counts = _partition(family, inner, train, fold)
            idx = sub[owner]
            require(np.isnan(offsets[idx]).all(), "repeated inner prediction")
            offsets[idx] = _direct(menu, idx, base_fit(fit))
            inner_counts[str(fold)] = counts
        require(np.array_equal(np.isfinite(offsets), train_key), "inner coverage mismatch")
        train_start, held_start = _starts(count, train), _starts(count, held)
        weights = {}
        for source, origin in d.origins.items():
            for name in TERMS:
                key = f"{source}_{name}"
                x = d.x[key]
                model = origin_tilt.fit(
                    train_start,
                    origin[train_key],
                    offsets[train_key],
                    x[train_key],
                    truth[train_key],
                    d.valid[train_key],
                )
                scores[key][held_key] = origin_tilt.apply(
                    model, held_start, origin[held_key], held_base, x[held_key], d.valid[held_key]
                )
                weights[key] = asdict(model)
        details[str(label)] = dict(outer=outer, inner=inner_counts, tilts=weights)
    require(all(np.isfinite(z).all() for z in scores.values()), "incomplete held predictions")
    return scores, details


def preservation(owner, d, scores):
    """Recompute full supported-plus-unsupported log mass by an independent reduction."""
    baseline = scores["direct"]

    def mass(positions, z):
        value = np.full(int(positions.max()) + 1, -np.inf)
        np.logaddexp.at(value, positions, z)
        return value[np.unique(positions)]

    errors = {}
    for source, origin in d.origins.items():
        positions = _index(owner, origin)
        base = mass(positions, baseline)
        for name in TERMS:
            key = f"{source}_{name}"
            z = scores[key]
            drift = float(np.max(np.abs(mass(positions, z) - base)))
            require(drift < 1e-10 and np.array_equal(z[~d.valid], baseline[~d.valid]), "origin mass drift")
            errors[key] = drift
    return errors
