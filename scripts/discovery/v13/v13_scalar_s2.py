"""Held Stage A sensitivity on literal common positions of the scalar inventory."""

import argparse
import json
from time import perf_counter

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import edit_transfer as source
from scripts.discovery import edit_transfer_held as held
from scripts.discovery import v13_scalar_swap as swap
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.v33.masked_policy import opaque

ROOT = swap.ROOT
PIN = "0f5e6579396ea96c22b15859ef5c060cd936f3739ade077fdbad90d0b90c28f8"
DIRECT = ("in_library", "formula_library")
FAMILIES = ("inverse", "forward", "omni", "analog")


def shared():
    db, _ = inputs.catalogue("history")
    panel = pl.read_parquet(
        checked(swap.audit.hist.ROOT / "ledger.parquet", swap.audit.hist.SHA), columns=["qid", "uid"]
    )
    qid = {opaque(u): q for q, u in panel.iter_rows()}
    released = json.loads(checked(ROOT / "swaps.json", PIN).read_bytes())
    prior = io.load(ROOT / "swaps.npz", released["payload"])
    require(
        sha(db.owners) == released["owners"] and np.array_equal(prior.owners, db.owners),
        "different benchmark",
    )
    for field, pin in swap.rank.KEY_TABLES.items():
        checked(swap.rank.catalogue.ISO / (field + ".npy"), pin)
    ids = np.unique(db.sid[db.sid >= 0])
    codes = swap.rank.witnesses(ids).astype("U14")
    slot = np.argsort(-np.where(db.sid >= 0, db.prices, -np.inf), axis=1, kind="stable")
    i, j = np.nonzero(np.take_along_axis(db.sid, slot, axis=1) >= 0)
    pos = slot[i, j]
    keys = np.full(db.sid.shape, "", "U14")
    keys[i, j] = codes[np.searchsorted(ids, db.sid[i, pos])]
    require(np.array_equal(keys[:, :25], prior.order[0]), "different scalar order")
    base = pl.DataFrame(
        dict(
            qid=np.array([qid[k] for k in db.owners])[i],
            mk=keys[i, j],
            owner=i,
            slot=j,
            inventory=db.groups[i, pos],
            scalar=db.prices[i, pos],
        )
    )
    stage, saved = swap.replay.offers(np.sort(panel["qid"].to_numpy()))
    require(stage.select(swap.replay.KEYS).equals(saved.select(swap.replay.KEYS)), "unaligned")
    raw = saved.select("qid", "ik14", "mk", "written").hstack(
        stage.select(held="s2", q_writer="q", pmi_writer="pmi", original="release")
    )
    common = base.join(raw, on=["qid", "mk"], how="inner", validate="1:1").filter(pl.col("held").is_finite())
    require(common.height == 28101 and not common["written"].any(), "unexpected held support")
    folds = pl.read_parquet(checked(held.PARITY, held.FOLDS), columns=["qid", "held_fold"]).unique()
    f = (
        held.features(source.COMP, source.STAGES, common)
        .join(folds, on="qid", how="left", validate="m:1")
        .sort("owner", "slot")
    )
    require(not f["held_fold"].null_count(), "missing fold")
    return keys, f, prior


def blocks(names):
    direct = {names.index(n) for n in DIRECT}
    raw = held.blocks(names)
    parts = {k: set(raw[k]) - direct for k in ("edit", "prior", *FAMILIES)}
    allcols = set(range(len(names))) - direct
    parts["formula"] = allcols - set.union(*parts.values())
    require(sum(map(len, parts.values())) == len(allcols), "overlapping features")
    physical = set.union(*(parts[k] for k in FAMILIES))
    parts["physical"] = physical
    parts["metadata"] = allcols - physical
    parts["relative"] = physical & set(raw["relative"])
    parts["raw"] = physical - parts["relative"]
    parts["library"] = {i for i, k in enumerate(names) if k.startswith("lib_")}
    parts["anb"] = parts["analog"] - parts["library"]
    parts["acquisition"] = {i for i, k in enumerate(names) if k in ("ppm", "abs_ppm", "query_mass")}
    parts["ppm_or_prior"] = parts["acquisition"] | parts["prior"]
    parts["all_library"] = parts["analog"] | parts["prior"]
    parts["formula_context"] = {i for i in physical if names[i].endswith(("_fgap", "_fmax_gap", "_fmean"))}
    parts["query_context"] = parts["relative"] - parts["formula_context"]
    for k in FAMILIES:
        parts[k + "_metadata"] = parts[k] | parts["metadata"]
    for a, b in (("omni", "inverse"), ("omni", "forward"), ("omni", "analog"), ("inverse", "forward")):
        parts[a + "_" + b] = parts[a] | parts[b]
    return parts, allcols, direct


def interventions(names):
    parts, allcols, direct = blocks(names)
    plans = {
        "held": (set(), set()),
        "clean": (set(), direct),
        "clear_prior": (set(), direct | parts["prior"]),
        "clear_metadata": (set(), direct | parts["metadata"]),
    }
    for k, cols in parts.items():
        plans["only_" + k] = (allcols - cols, direct)
        if k not in {a + "_metadata" for a in FAMILIES} and not k.startswith(("omni_", "inverse_")):
            plans["remove_" + k] = (cols, direct)
    return plans, parts


def evaluate(f):
    import lightgbm as lgb

    names = json.loads(checked(held.MODEL / "contract.json", held.CONTRACT).read_text())["features"]
    plans, parts = interventions(names)
    x = f.select(names).to_numpy(order="c").astype(np.float32)
    med = (
        f.select([pl.col(k).fill_nan(None).median().over("owner") for k in names])
        .to_numpy(order="c")
        .astype(np.float32)
    )
    scores = np.full((len(f), len(plans)), np.nan)
    for fold, pin in enumerate(held.BOOSTERS):
        start = perf_counter()
        model = lgb.Booster(model_file=str(checked(held.MODEL / f"fold{fold}.txt", pin)))
        require(names == model.feature_name(), "different columns")
        ix = f["held_fold"].to_numpy() == fold
        live, anchor = x[ix], med[ix]
        for j, (replace, zero) in enumerate(plans.values()):
            z = live.copy()
            if replace:
                z[:, list(replace)] = anchor[:, list(replace)]
            if zero:
                z[:, list(zero)] = 0
            scores[ix, j] = model.predict(z, num_threads=grant())
        error = np.abs(scores[ix, 0] - f["held"].to_numpy()[ix]).max()
        print(fold, int(ix.sum()), "max error", error, "s", perf_counter() - start, flush=True)
        require(error < 1e-8, "historical held scores differ")
    require(np.isfinite(scores).all(), "nonfinite replay")
    return dict(zip(plans, scores.T, strict=True)), {
        k: [names[j] for j in sorted(v)] for k, v in parts.items()
    }


def orders(keys, owner, slot, values, group=None):
    fields = [slot, -values]
    if group is not None:
        fields.append(group)
    fields.append(owner)
    ix = np.lexsort(tuple(fields))
    fields[1] = slot
    dst = np.lexsort(tuple(fields))
    out = keys.copy()
    out[owner[dst], slot[dst]] = keys[owner[ix], slot[ix]]
    return out[:, :25].copy()


def c2(f):
    measured = f.filter(pl.col("q_writer").is_finite() & pl.col("pmi_writer").is_finite())

    def normalize(col):
        v = pl.col(col).cast(pl.Float64)
        return (
            ((v - v.mean().over("owner", "inventory")) / v.std().over("owner", "inventory"))
            .fill_nan(0)
            .fill_null(0)
        )

    y = measured.select(
        "held",
        "q_writer",
        "pmi_writer",
        "original",
        "scalar",
        oldmix=normalize("held") + 2 * normalize("q_writer"),
        newmix=normalize("scalar") + 2 * normalize("q_writer"),
    )
    return measured, {k: y[k].to_numpy() for k in y.columns}


def issue():
    keys, f, prior = shared()
    print("common", len(f), flush=True)
    scores, blocks = evaluate(f)
    result = {}
    for k, values in scores.items():
        result[k] = orders(keys, f["owner"].to_numpy(), f["slot"].to_numpy(), values)
    require(np.array_equal(result["held"], prior.order[swap.ALL.index("s2")]), "different held rank")
    small, limited = c2(f)
    for k, values in limited.items():
        result["joint_" + k] = orders(
            keys, small["owner"].to_numpy(), small["slot"].to_numpy(), values, small["inventory"].to_numpy()
        )
    require(np.array_equal(result["joint_scalar"], prior.order[0]), "changed scalar positions")
    return dict(
        arms=list(result),
        blocks=blocks,
        common=len(f),
        joint=len(small),
        program=digest(__file__),
        release=PIN,
        payload=io.save(ROOT / "s2.npz", order=np.stack(list(result.values()))),
    )


def grade(pin):
    d = json.loads(checked(ROOT / "s2.json", pin).read_bytes())
    require(d["program"] == digest(__file__) and d["release"] == PIN, "changed intervention")
    prior = io.load(ROOT / "swaps.npz", json.loads(checked(ROOT / "swaps.json", PIN).read_bytes())["payload"])
    panel = swap.audit.align(prior.owners)
    order = io.load(ROOT / "s2.npz", d["payload"]).order
    target = panel["truth_key"].to_numpy().astype("U14")
    hit = np.concatenate((prior.order[:2], order)) == target[None, :, None]
    rr = np.where(hit.any(2), 1 / (1 + hit.argmax(2)), 0)
    values = dict(zip(["scalar", "v13", *d["arms"]], rr, strict=True))
    pairs = (
        [("v13", "scalar")]
        + [(a, "scalar") for a in d["arms"] if a != "joint_scalar"]
        + [(a, "clean") for a in d["arms"] if not a.startswith("joint_") and a != "clean"]
    )
    return dict(lock=pin, **swap.audit.summarize(panel, values, pairs, {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if args.pin:
            io.publish(ROOT / "s2_grade.json", scope, **grade(args.pin))
        else:
            io.publish(ROOT / "s2.json", scope, **issue())
