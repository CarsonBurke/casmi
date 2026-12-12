"""Assemble only observable competition on the compact 41705 mixed examples."""

from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp

from scripts.discovery import rival_mask_draw as draw
from scripts.discovery import rival_mask_store as store
from scripts.discovery import rival_offset as offset
from scripts.discovery.refit_model_data import require


def selection(b):
    n = len(b.owners)
    intact = b.target()
    live = intact < 15
    forced = np.where(live, intact + 1, 0)
    h = np.arange(n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    h = (h ^ (h >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> 27)) * np.uint64(0x94D049BB133111EB)
    h ^= h >> 31
    random = 1 + ((h >> 3) % 15).astype(np.int64)
    rows = []
    orders = []
    labels = []
    strata = []
    for k, (order, active) in enumerate(
        ((np.zeros(n, int), np.ones(n, bool)), (forced, live), (random, ((h % 8) == 0) & (random != forced)))
    ):
        y = b.target(order)
        i = np.flatnonzero(active & (y < store.WIDTH))
        rows.append(i)
        orders.append(order[i])
        labels.append(y[i])
        strata.append(np.full(len(i), k))
    return tuple(np.concatenate(x) for x in (strata, rows, labels, orders))


def axis(b):
    role, i, y, k = selection(b)
    db, h = store.addresses(k, len(k))
    valid_h = store.resolve(b._classes[i], b._native[i], db, h)
    valid = np.column_stack((np.ones_like(db, bool), valid_h))
    position = np.where(valid, i[:, None] * 144 + np.column_stack((db, h.astype(np.int64) + 128)), -1)
    native = b._native[i[:, None], np.column_stack((db, h + 16))]
    price = np.where(valid, native - np.where(valid, native, -np.inf).max(1, keepdims=True), 0.0)
    identity = offset.identity(role, i, y, position, price)
    held = b.held[i]
    require(
        np.array_equal(np.bincount(role[held]), [3537, 456, 418]) and valid[np.arange(len(i)), y].all(),
        "changed assignment",
    )
    return SimpleNamespace(
        role=role,
        owners=i,
        target=y,
        position=position,
        price=price,
        identity=identity,
        valid=valid,
        held=held,
        fold=b.folds[i],
        family=b.family[i],
    )


def topology():
    """Only the active edit path's pre-transfer atom states. No reference graph comparison."""
    x = draw.p.load(draw.rank.producer.bits.PRODUCTS)
    rank, _ = draw.rank.load(draw.PIN)
    _, (ao, bo, atom, bond) = draw.p.read_geometry()
    ix = rank.index[:, :, :4]
    row = x.row[x.index][:, :, None]
    edge, side, old, dest = np.moveaxis(x.op[np.maximum(ix, 0)], -1, 0)
    start = bo[row]
    w = bond[np.where(ix >= 0, start + edge, 0)]
    root = (w >> ((1 - side) * 8)) & 255
    require((((w >> (side * 8)) & 255) == old)[ix >= 0].all(), "incorrect path orientation")

    def state(pos):
        a = atom[np.where(ix >= 0, ao[row] + pos, 0)]
        element = a & 15
        deg = (a >> 4) & 7
        return element, deg, (a >> 7) & 15, (a >> 16) & 1, ((a >> 17) & 3) > 0

    ze, de, he, ar, re = state(old)
    zn, dn, hn, an, rn = state(dest)
    zm, dm, _, am, rm = state(root)
    fields = [
        de,
        dn,
        dm,
        he,
        hn,
        ar,
        an,
        am,
        re,
        rn,
        rm,
        ze == zn,
        ze != 0,
        zn != 0,
        zm != 0,
        (zn != 0) & (zm != 0),
        (ze != 0) & (zm != 0),
        dn >= 3,
        de == 1,
        dm == 1,
        ze == 3,
        zn == 3,
        zm == 3,
        zn == 2,
        zm == 2,
    ]
    return np.stack(fields, axis=-1).reshape(len(ix), 12, -1).astype(np.float32)


def observe(b, x):
    """Feature construction has no target, role or removed-rank parameter."""
    owner = x.owners[:, None]
    db = x.position[:, :15] % 144
    donors = np.repeat(db[:, :2], 4, axis=1)
    h = (4 * donors + np.arange(8) % 4).astype(np.int32)
    tokens = b._classes[owner, h + 16]
    listed = b._classes[owner, db]
    valid = x.valid[:, 15:]
    visible = tokens > 0
    conflict = (tokens[:, :, None] == listed[:, None, :]).any(2)
    same = (tokens[:, :, None] == tokens[:, None, :]) & visible[:, :, None]
    repeated = same.sum(2) > 1
    cover = visible & ~conflict
    native = b._native[owner, h + 16].astype(np.float64)
    db_native = b._native[owner, db].astype(np.float64)
    joint = b._price[owner, db]
    joint = joint - joint[:, :1]
    parent_native = b._native[owner, donors]
    parent_joint = b._price[owner, donors] - b._price[owner, db[:, :1]]
    db_max = db_native.max(1, keepdims=True)
    anchor = native - db_max
    gain = native - parent_native
    h_top = np.where(valid, anchor, -1e3).max(1, keepdims=True)
    h_delta = np.where(valid, anchor - h_top, 0.0)
    parent_top = np.repeat(np.where(visible, native, -1e3).reshape(-1, 2, 4).max(2), 4, axis=1)
    sister_delta = np.where(visible, native - parent_top, 0)
    parent_id = np.broadcast_to(np.arange(8) // 4, h.shape)
    siblings = valid.reshape(-1, 2, 4).sum(2)
    connected = np.repeat((cover & repeated).reshape(-1, 2, 4).sum(2), 4, axis=1)
    formula = b._groups[owner, db]
    agree = formula[:, :1] == formula[:, 1:2]
    group_count = (formula == formula[:, :1]).sum(1)
    # All selected paths, even those that lose within-slate alias merging, remain observable.
    path = topology()[owner, h]
    site = np.column_stack((np.arange(8) % 4,))[..., 0]
    more = [
        h_delta,
        np.minimum(h_delta, -1),
        gain,
        np.maximum(gain, 0),
        sister_delta,
        parent_joint.clip(-10),
        parent_native - db_max,
        parent_id,
        repeated,
        np.repeat(siblings, 4, axis=1),
        connected,
        np.broadcast_to(site, h.shape),
    ]
    choice = np.concatenate((np.stack(more, axis=-1).astype(np.float32), path), axis=-1)
    choice[~valid] = 0.0
    prob = joint - logsumexp(joint, axis=1, keepdims=True)
    alt = np.sort(db_native, axis=1)[:, ::-1]
    features = [
        *joint[:, [1, 2, 3, 7, 14]].T,
        *(db_native[:, :3] - db_max).T,
        *(alt[:, [1, 3, 7, 14]] - db_max).T,
        -prob[:, 0],
        -(np.exp(prob) * prob).sum(1),
        logsumexp(db_native - db_max, axis=1),
        agree[:, 0],
        group_count,
        db_native.argmax(1),
        valid.sum(1),
        repeated.sum(1),
        conflict.sum(1),
        visible.sum(1),
        h_top[:, 0],
        *siblings.T,
    ]
    for flag in (valid, valid & repeated, conflict):
        features.append(np.where(flag, anchor, -20.0).max(1))
    for j in (0, 4):
        s = slice(j, j + 4)
        for flag in (conflict, cover, repeated & cover):
            features.extend((flag[:, s].sum(1), np.where(flag[:, s], gain[:, s], -20.0).max(1)))
        top = np.where(cover[:, s], gain[:, s], -20.0)
        ordered = np.sort(top, axis=1)
        features.extend((ordered[:, -1] - ordered[:, -2], ordered[:, -1] - ordered[:, 0]))
        best = top.argmax(1) + j
        features.extend(
            np.where(
                cover[:, s].any(1)[:, None],
                path[np.arange(len(best)), best][:, [0, 1, 2, 11, 12, 13, 14, 15, 16]],
                0,
            ).T
        )
    features = np.column_stack(features).astype(np.float32)
    require(np.isfinite(features).all() and np.isfinite(choice).all(), "invalid likelihood basis")
    return SimpleNamespace(
        source=features, choice=choice, anchor=np.where(valid, anchor, -1e6), db=joint, valid=valid
    )
