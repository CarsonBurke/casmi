"""Train calibrated source and product likelihoods, conditionally within each upstream receiver."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import guided_fit_offset as offset
from scripts.discovery import rival_offset_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha

store = offset.store
ROOT = store.ROOT


def axis(b):
    role, i, y, k = fit.features.selection(b)
    db, h = store.addresses(k, len(k))
    valid_h = store.original.resolve(b._classes[i], b._native[i], db, h)
    valid = np.column_stack((np.ones_like(db, bool), valid_h))
    pos = np.where(valid, i[:, None] * 144 + np.column_stack((db, h.astype(np.int64) + 128)), -1)
    native = b._native[i[:, None], np.column_stack((db, h + 16))].astype(np.float32)
    price = np.where(valid, native - np.where(valid, native, -np.inf).max(1, keepdims=True), 0.0)
    identity = offset.identity(role, i, y, pos, price)
    require(valid[np.arange(len(i)), y].all(), "ineligible label")
    return SimpleNamespace(
        role=role,
        owners=i,
        target=y,
        position=pos,
        price=price,
        identity=identity,
        valid=valid,
        held=b.held[i],
        fold=b.folds[i],
        family=b.family[i],
    )


def observe(b, x):
    """Resolve only compacted visible competitions. Global alias tokens are equality-only."""
    i = x.owners[:, None]
    db = x.position[:, :15] % 144
    h = db[:, :1] * 8 + np.arange(8)
    token = b._classes[i, h + 16]
    active = token > 0
    overlaps = (token[:, :, None] == b._classes[i, db][:, None, :]).any(2)
    valid = x.valid[:, 15:]
    require(
        np.array_equal(valid, store.original.resolve(b._classes[x.owners], b._native[x.owners], db, h)),
        "bad eligibility",
    )
    listed = b._native[i, db].astype(np.float64)
    joint = b._price[i, db]
    joint = joint - joint[:, :1]
    prob = joint - logsumexp(joint, axis=1, keepdims=True)
    base = listed.max(1, keepdims=True)
    offer = b._native[i, h + 16].astype(np.float64)
    anchor = offer - base
    gain = offer - listed[:, :1]
    eq = b._equation[i, h]
    similarity = b._similarity[i, h]
    consensus = b._witness[i, h].astype(np.float64)
    evidence = b._evidence[i, h]
    energy = b._combined[i, h]
    same_parent = (eq[:, :, None] == eq[:, None, :]) & active[:, None, :]
    same_shift = (eq[:, :, None] // 2 == eq[:, None, :] // 2) & active[:, None, :]
    related = (same_parent & valid[:, None, :]).sum(2)
    family_best = np.where(same_parent, offer[:, None, :], -1e3).max(2)
    gap = offer - np.where(valid, offer, -1e3).max(1, keepdims=True)
    score_gap = energy - np.where(valid, energy, -1e3).max(1, keepdims=True)
    direct, count, pair, pair_count, cuts = np.moveaxis(evidence, -1, 0)
    rank = np.broadcast_to(np.arange(8), eq.shape)
    choice = [
        gap,
        np.maximum(gap, -1),
        offer - family_best,
        score_gap,
        related,
        same_shift.sum(2),
        (same_parent & overlaps[:, None, :]).sum(2),
        rank,
        rank == 0,
        consensus > 1,
        np.log1p(consensus),
        similarity,
        similarity**2,
        eq % 2,
        direct,
        count,
        pair,
        pair_count,
        np.log1p(cuts),
    ]
    for shift in range(6):
        same = eq // 2 == shift
        choice.extend((same, same * similarity, same * gap))
    choice = np.stack(choice, axis=2).astype(np.float32)
    choice[~valid] = 0
    alt = np.sort(listed, axis=1)[:, ::-1]
    formula = b._groups[i, db]
    features = [
        *joint[:, [1, 2, 3, 7, 14]].T,
        *(listed[:, :3] - base).T,
        *(alt[:, [1, 3, 7, 14]] - base).T,
        -prob[:, 0],
        -(np.exp(prob) * prob).sum(1),
        logsumexp(listed - base, axis=1),
        listed.argmax(1),
        (formula == formula[:, :1]).sum(1),
        formula[:, 0] == formula[:, 1],
        valid.sum(1),
        overlaps.sum(1),
        active.sum(1),
        (valid & (consensus > 1)).sum(1),
        np.where(valid, related, 0).max(1),
    ]
    r = np.arange(len(valid))
    for mask in (valid, overlaps):
        best = np.where(mask, energy, -1e3).argmax(1)
        for value in (anchor, gain, energy - base, consensus, similarity, direct, count, pair, pair_count):
            features.extend(
                (np.where(mask, value, -20.0).max(1), np.where(mask.any(1), value[r, best], -20.0))
            )
        for j in range(6):
            features.append((mask & (eq // 2 == j)).sum(1))
    matrix = np.column_stack(features).astype(np.float32)
    require(np.isfinite(matrix).all() and np.isfinite(choice).all(), "nonfinite context")
    return SimpleNamespace(
        source=matrix, choice=choice, db=joint, valid=valid, anchor=np.where(valid, anchor, -1e6)
    )


def run(scope, pin):
    b = store.load(pin)
    x = axis(b)
    print(x.identity, np.bincount(x.role), np.bincount(x.role[x.held]), flush=True)
    u = observe(b, x)
    result = {arm: np.full(x.price.shape, np.nan, np.float32) for arm in fit.ARMS}
    reports = []
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for take, out, report in pool.map(lambda split: fit.fit(x, u, split), fit.partitions(x)):
            for name, a in out.items():
                require(np.isnan(result[name][take]).all(), "repeat price")
                result[name][take] = a
            reports.append(report)
    require(all(np.isfinite(a).all() for a in result.values()), "missing prices")
    path = ROOT / "models.json"
    with path.open("x") as f:
        json.dump(reports, f, allow_nan=False)
    path.chmod(0o444)
    payload = store.io.save(ROOT / "offsets.npz", **result)
    store.io.publish(
        ROOT / "prior.json",
        scope,
        program=digest(__file__),
        fit=digest(fit.__file__),
        selection=digest(fit.features.__file__),
        loader=digest(offset.__file__),
        adapter=digest(store.__file__),
        bank=pin,
        axis=x.identity,
        payload=payload,
        models=digest(path),
        held=sha(x.held),
        families=sha(x.family),
        roles=sha(x.fold),
        training_only=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        run(scope, parser.parse_args().pin)
