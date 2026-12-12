"""Isolate the historical contribution of portable public evidence on fixed scalar decisions."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import transfer_prior_lookup as public
from scripts.discovery import v13_scalar_s2 as base
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = base.ROOT
PARAMS = dict(
    objective="lambdarank",
    learning_rate=0.05,
    num_leaves=7,
    min_data_in_leaf=35,
    max_bin=63,
    lambda_l2=2,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
)
ROUNDS = 64


def splits(family, pool):
    for key, groups in (("family", family % 5), ("source", pool)):
        for val in np.unique(groups):
            test = groups == val
            train = ~np.isin(family, family[test])
            yield key, str(val), train, test


def train(x, y, offset, owner, active, receiver):
    import lightgbm as lgb

    ix = active[owner]
    group = np.bincount(owner[ix])
    require(np.all(np.diff(owner[ix]) >= 0) and np.count_nonzero(group) == y[ix].sum(), "wrong grouping")
    data = lgb.Dataset(x[ix], label=y[ix], group=group[group > 0], init_score=offset[ix])
    model = lgb.train(dict(PARAMS, num_threads=grant()), data, ROUNDS)
    return model.predict(x[receiver], num_threads=grant()) + offset[receiver]


def crossfit(arms, panel, keys, owner, slot, offset):
    family = panel["merged_family"].to_numpy()
    truth = panel["truth_key"].to_numpy().astype("U14")
    require(np.isfinite(offset).all(), "missing scalar")
    y = (keys[owner, slot] == truth[owner]).astype(np.int32)
    counts = np.bincount(owner, minlength=len(panel))
    pos = np.bincount(owner, weights=y, minlength=len(panel))
    require(pos.max() == 1, "duplicate truth")
    eligible = (counts > 1) & (pos == 1)
    out = {}
    folds = {}
    for key, value, train_set, test_set in splits(family, panel["pool"].to_numpy()):
        active = eligible & train_set
        receiver = test_set[owner]
        folds[key + "_" + value] = dict(
            train=int(active.sum()),
            rows=int(active[owner].sum()),
            test=int(test_set.sum()),
            active=sha(active),
            receiver=sha(test_set),
        )
        for arm, features in arms.items():
            result = out.setdefault(key + "_" + arm, np.full(len(owner), np.nan))
            require(np.isnan(result[receiver]).all(), "multiple reads")
            result[receiver] = train(features, y, offset, owner, active, receiver)
        print(key, value, int(active.sum()), flush=True)
    require(all(np.isfinite(a).all() for a in out.values()), "unscored")
    return out, dict(
        folds=folds,
        eligible=int(eligible.sum()),
        reached=int(pos.sum()),
        features={k: sha(np.ascontiguousarray(x)) for k, x in arms.items()},
    )


def portable(counts):
    return dict(
        counts=counts[:, :6],
        membership=counts[:, 6:],
        public=counts,
        synonyms=counts[:, 1:2],
        literature=counts[:, :1],
        pc=counts[:, :4],
        natural=counts[:, 4:],
        minimal=counts[:, [0, 1, 6, 7]],
    )


def shared_arms(names, x, parts, portable_data):
    def columns(k):
        return x[:, sorted(parts[k])]

    prior = columns("prior")
    z = dict(
        public=portable_data,
        old_prior=prior,
        physics=columns("physical"),
        old_counts=x[:, [names.index("log_" + k) for k in public.COUNTS]],
        old_membership=x[:, [names.index(k) for k in ("in_pubchem", "in_coconut", "in_lotus")]],
        np_like=x[:, [names.index("np_likeness")]],
    )
    for k in (*base.FAMILIES, "physical"):
        z[k + "_prior"] = np.column_stack((columns(k), prior))
    return z


def reduced(f, x, parts):
    import lightgbm as lgb

    med = np.nanmedian(x, axis=0)
    out = {}
    for fold, pin in enumerate(base.held.BOOSTERS):
        model = lgb.Booster(model_file=str(checked(base.held.MODEL / f"fold{fold}.txt", pin)))
        ix = f["held_fold"].to_numpy() == fold
        for filler, value in (("median", med), ("zero", 0)):
            for k in (*base.FAMILIES, "physical", "omni_forward", "omni_analog", "inverse_forward"):
                subset = sorted(parts["prior"] | parts[k])
                a = np.broadcast_to(value, (int(ix.sum()), x.shape[1])).astype(np.float32, copy=True)
                a[:, subset] = x[np.ix_(ix, subset)]
                a[:, [model.feature_name().index(j) for j in base.DIRECT]] = 0
                out.setdefault(filler + "_" + k, np.empty(len(f)))[ix] = model.predict(a, num_threads=grant())
    return out


def issue():
    keys, f, prior = base.shared()
    db, _ = base.inputs.catalogue("history")
    panel = base.swap.audit.align(prior.owners)
    sort = np.argsort(-np.where(db.sid >= 0, db.prices, -np.inf), axis=1, kind="stable")
    sid = np.take_along_axis(db.sid, sort, axis=1)
    require(np.array_equal(sid >= 0, keys != ""), "wrong padding")
    data = public.project(sid, masked=True)
    i, j = np.nonzero(sid >= 0)
    a, b = f["owner"].to_numpy(), f["slot"].to_numpy()
    price = np.take_along_axis(db.prices, sort, axis=1).astype(np.float64)
    require(np.array_equal(price[a, b], f["scalar"].to_numpy()), "wrong positions")
    order = {}
    scores = {}
    names = json.loads(checked(base.held.MODEL / "contract.json", base.held.CONTRACT).read_text())["features"]
    parts, _, _ = base.blocks(names)
    x = f.select(names).to_numpy(order="c").astype(np.float32)
    common = reduced(f, x, parts)
    common["held"] = f["held"].to_numpy()
    models = shared_arms(names, x, parts, data[a, b])
    prediction, report = crossfit(models, panel, keys, a, b, price[a, b])
    common.update(prediction)
    full, full_report = crossfit(portable(data[i, j]), panel, keys, i, j, price[i, j])
    for tag, rows, cols, estimates in (("common", a, b, common), ("full", i, j, full)):
        for k, v in estimates.items():
            order[tag + "_" + k] = base.orders(keys, rows, cols, v)
        scores[tag] = np.stack(list(estimates.values()))
        scores[tag + "_owner"] = rows
        scores[tag + "_slot"] = cols
    require(np.array_equal(order["common_held"], prior.order[base.swap.ALL.index("s2")]), "changed control")
    payload = io.save(ROOT / "residual.npz", **scores, keys=keys, order=np.stack(list(order.values())))
    return dict(
        arms=list(order),
        program=digest(__file__),
        release=base.PIN,
        public=public.provenance(True),
        common=report,
        full=full_report,
        params=PARAMS,
        rounds=ROUNDS,
        payload=payload,
    )


def grade(pin):
    d = json.loads(checked(ROOT / "residual.json", pin).read_bytes())
    require(d["program"] == digest(__file__) and d["release"] == base.PIN, "changed model")
    prior = io.load(
        ROOT / "swaps.npz", json.loads(checked(ROOT / "swaps.json", base.PIN).read_bytes())["payload"]
    )
    panel = base.swap.audit.align(prior.owners)
    z = io.load(ROOT / "residual.npz", d["payload"])
    target = panel["truth_key"].to_numpy().astype("U14")
    hit = np.concatenate((prior.order[:2], z.order)) == target[None, :, None]
    rr = np.where(hit.any(2), 1 / (1 + hit.argmax(2)), 0)
    values = dict(zip(["scalar", "v13", *d["arms"]], rr, strict=True))
    pairs = (
        [("v13", "scalar")]
        + [(a, "scalar") for a in d["arms"]]
        + [(a, "common_held") for a in d["arms"] if a != "common_held"]
    )
    return dict(lock=pin, **base.swap.audit.summarize(panel, values, pairs, {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if args.pin:
            io.publish(ROOT / "residual_grade.json", scope, **grade(args.pin))
        else:
            io.publish(ROOT / "residual.json", scope, **issue())
