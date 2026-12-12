"""Post-grade accounting of exact canonical blocker categories, with no retained answer addresses."""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import MetricKeys
from casmi.eval.transfer import checked
from scripts.discovery import retrieval_early_grade as early
from scripts.discovery import retrieval_free_grade as old
from scripts.discovery import round_grade, system_grade, v13_ko_rank_inputs, v13_scalar_audit
from scripts.discovery.refit_model_data import digest, require
from scripts.kaggle import v13_replay

ROOT = Path("data/tmp/discovery_retrieval_blockage_20261212")
FIT = "97f3a560df26ba15b09278af882428b112a69a7eab8eb900a2bad582ec00d787"
FREE = "cf5a3a09ba5acca039c1df751d0436812e3a1b23c345eccb229a4a12c21f616e"


def panel(name):
    if name == "w1":
        archive = old.issue.previous.previous.drawings
        ids, axis, _, _ = archive.axes()
        slots = (
            pl.scan_parquet(checked(archive.archive.ROOT / "v13_slates.parquet", archive.archive.SLATES))
            .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(axis["qid"].unique().implode()))
            .select("qid", "ik14", "member", "written", "formula", "score", "mk")
            .collect()
        )
        require(slots.select("qid", "ik14").equals(axis.select("qid", "ik14")), "W1 price axis drift")
        owners = v13_scalar_audit.align(ids)
        flags = v13_scalar_audit.cells(owners)
        masks = {k: flags[k] for k in ("all", "v13_C1C2", "c3", "C2_truth_in_np_db", "C2_np", "C3_np")}
        family = owners["merged_family"].to_numpy()
        z = slots["score"].to_numpy()
        canonical = slots["mk"].to_numpy()
    else:
        slots, owners, _ = v13_ko_rank_inputs.acquire(name, corrected=True)
        original = old.issue.previous.inputs.slots(name)
        require(slots.select(original.columns).equals(original), "literal order drift")
        owners = owners.sort("qid")
        family = owners["family"].to_numpy()
        masks = {"all": np.ones(len(owners), bool)}
        (module, bundle), _, weights = v13_ko_rank_inputs.readers()
        z, _ = v13_replay.score_by_owner(module, slots.drop("smiles"), bundle, weights)
        canonical = np.char.decode(MetricKeys().keys(slots["smiles"], require_cached=True), "ascii")
    labels = owners.select("qid", "truth_key")
    index = slots.select("qid").join(
        labels.with_row_index("owner"), on="qid", how="left", validate="m:1", maintain_order="left"
    )
    require(index["owner"].null_count() == 0, "unknown owner")
    member = (slots["member"] & ~slots["written"]).to_numpy()
    return (
        slots,
        z,
        canonical,
        index["owner"].to_numpy(),
        member,
        labels["truth_key"].to_numpy(),
        family,
        masks,
    )


def attribution(live, counts):
    subsets = np.arange(16)[:, None]
    belongs = (subsets >> np.arange(4)) & 1
    rank = 1 + belongs @ counts.T
    rr = np.where(rank <= 25, live[None, :] / rank, 0)
    credit = np.zeros_like(counts, dtype=float)
    for i in range(4):
        for j in np.flatnonzero(belongs[:, i] == 0):
            credit[:, i] += (rr[j] - rr[j | (1 << i)]) / (4 * comb(3, int(belongs[j].sum())))
    require(np.allclose(credit.sum(1), live - rr[-1]), "loss partition")
    return dict(raw=rr[-1], formula=rr[3], source=rr[5], intersection=rr[1], retained=rr[0]), credit


def blockers(order, owner, canonical, truth, formula, member, unique=False):
    if not unique:
        selected = (
            pl.DataFrame(dict(owner=owner[order], mk=canonical[order]))
            .with_row_index("i")
            .unique(["owner", "mk"], keep="first", maintain_order=True)["i"]
            .to_numpy()
        )
        order = order[selected]
    group = owner[order]
    target = canonical[order] == truth[group]
    addresses = np.flatnonzero(target)
    ix = group[addresses]
    require(len(ix) == len(np.unique(ix)), "multiple representatives")
    found = np.zeros(len(truth), bool)
    found[ix] = True
    stop = np.zeros(len(truth), dtype=int)
    stop[ix] = addresses
    taken = np.flatnonzero(np.arange(len(order)) < stop[group])
    competitor = order[taken]
    g = group[taken]
    actual = order[stop[g]]
    kind = (formula[competitor] != formula[actual]).astype(int) * 2 + (member[competitor] != member[actual])
    counts = np.bincount(4 * g.astype(int) + kind, minlength=4 * len(truth)).reshape(-1, 4)
    return attribution(found, counts)


def run(name):
    prices = early.issue.read(name, early.PIN)
    other = old.issue.read(name, FIT, FREE)
    require(np.array_equal(prices["duplex"], other["duplex"]), "price drift")
    slots, z, keys, owner, member, truth, family, masks = panel(name)
    terms = {"v13": z, **{k: v for k, v in prices.items() if k != "depth"}, "free": other["free"]}
    pos = old.source_positions(slots, z, member)
    formula = slots["formula"].rank("dense").to_numpy()
    alias = (
        pl.DataFrame(dict(owner=owner, mk=keys, formula=formula, member=member))
        .group_by("owner", "mk")
        .agg(pl.col("formula").n_unique(), pl.col("member").n_unique())
    )
    unique = len(alias) == len(owner)
    controls = {"w1": 0.780506, "h1": 0.554422, "np500": 0.834846}
    weights = (
        np.where(masks["v13_C1C2"], 0.85 / 607, 0.15 / 238)
        if name == "w1"
        else np.full(len(truth), 1 / len(truth))
    )
    values = {}
    credit = {}
    for tag, score in terms.items():
        require(len(score) == len(owner), "owner projection")
        order = np.lexsort((pos.key, -score, owner))
        rows, gap = blockers(order, owner, keys, truth, formula, member, unique)
        values.update({tag + "_" + k: v for k, v in rows.items()})
        credit[tag] = (weights @ gap).tolist()
        by_rank = np.lexsort((pos.rank, -score, pos.group))
        new = pos.rank.copy()
        new[by_rank] = pos.rank[pos.original]
        order = np.lexsort((new, owner))
        values[tag + "_fixed"] = blockers(order, owner, keys, truth, formula, member, unique)[0]["raw"]
    require(abs(weights @ values["v13_raw"] - controls[name]) < 0.00000051, "baseline parity")
    require(np.array_equal(values["v13_fixed"], values["v13_raw"]), "control order")
    require(
        abs(weights @ values["duplex_raw"] - {"w1": 0.16614, "h1": 0.04992, "np500": 0.05358}[name])
        < 0.0000051,
        "Duplex parity",
    )
    pairs = [
        (a + "_" + m, b + "_" + m)
        for a, b in (("duplex", "v13"), ("e6", "duplex"))
        for m in ("raw", "formula", "source", "intersection", "fixed")
    ]
    if name == "w1":
        result = system_grade.intervals(family, masks, values, pairs)
    else:
        changes = np.stack([values[a] - values[b] for a, b in pairs], axis=1)
        point, band = round_grade.intervals(family, changes[:, :, None])
        result = dict(
            scores={"all": {k: float(weights @ v) for k, v in values.items()}},
            contrasts={
                a + " - " + b: {
                    "all": dict(
                        delta=float(weights @ changes[:, i]),
                        ci95=point[i, 0].tolist(),
                        simultaneous95=band[i, 0].tolist(),
                    )
                }
                for i, (a, b) in enumerate(pairs)
            },
        )
    return dict(
        **result,
        credit=credit,
        aliases=len(owner) - len(alias),
        formula_changes=int((alias["formula"] > 1).sum()),
        member_changes=int((alias["member"] > 1).sum()),
        code=digest(__file__),
        early=early.PIN,
        free=FREE,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, choices=("w1", "h1", "np500"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = run(args.name)
    result.update(scope=scope.report(), process=usage.process())
    ROOT.mkdir(exist_ok=True)
    path = ROOT / f"{args.name}.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result["process"], result["scope"])
