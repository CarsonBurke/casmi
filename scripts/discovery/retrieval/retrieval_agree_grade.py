"""Within-formula candidate swaps on fixed archive score positions."""

import argparse
import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import MetricKeys
from casmi.eval.transfer import checked
from scripts.discovery import retrieval_agree_issue as issue
from scripts.discovery import round_grade, system_grade, v13_ko_rank_inputs, v13_scalar_audit
from scripts.discovery.refit_model_data import digest, require
from scripts.kaggle import v13_replay

SLOPES = (0.125, 0.25, 0.5, 1.0)


class Positions:
    def __init__(self, slots, z):
        self.z = z
        self.key = slots["ik14"].to_numpy().astype("S14")
        self.owner = slots["qid"].to_numpy()
        self.group = slots.select(pl.struct("qid", "formula").rank("dense")).to_series().to_numpy()
        self.fixed = slots["formula"].fill_null("").eq("").to_numpy()
        self.base = np.lexsort((self.key, -z, self.owner))
        self.rank = np.empty_like(self.base)
        self.rank[self.base] = np.arange(len(self.base))
        self.original = np.lexsort((self.rank, self.group))

    def adjust(self, raw, slope):
        z = self.z + raw * slope
        z[self.fixed] = self.z[self.fixed]
        current = np.lexsort((self.rank, -z, self.group))
        rank = np.empty_like(current)
        rank[current] = self.rank[self.original]
        require(
            np.array_equal(self.group[self.base[rank]], self.group)
            and np.array_equal(rank[self.fixed], self.rank[self.fixed]),
            "changed formula schedule",
        )
        return -rank.astype(np.float64)


def w1(prices):
    d = issue.previous.drawings
    ids, slots, _, _ = d.axes()
    names = slots["qid"].unique().implode()
    saved = (
        pl.scan_parquet(checked(d.archive.ROOT / "v13_slates.parquet", d.archive.SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(names))
        .select("qid", "ik14", "formula", "mk", "score")
        .collect()
    )
    require(saved.select("qid", "ik14").equals(slots.select("qid", "ik14")), "order drift")
    panel = v13_scalar_audit.align(ids)
    owner = slots["owner"].to_numpy()
    keys = saved["mk"].to_numpy()
    truth = panel["truth_key"].to_numpy()
    valid = keys == truth[owner]
    require(valid.sum() == len(np.unique(owner[valid])) == 792, "wrong answer support")
    start = np.bincount(owner, minlength=len(ids)).cumsum() - np.bincount(owner, minlength=len(ids))
    tie = saved["ik14"].to_numpy().astype("S14")

    def outcome(score):
        order = np.lexsort((tie, -score, owner))
        target = np.flatnonzero(valid[order])
        ix = owner[order[target]]
        rank = 1 + target - start[ix]
        rr = np.zeros(len(ids))
        rr[ix] = np.where(rank <= 25, 1 / rank, 0)
        return rr

    masks = {k: v for k, v in v13_scalar_audit.cells(panel).items() if v.any()}
    z = saved["score"].to_numpy()
    require(np.array_equal(outcome(z), panel["v13_raw_window"].to_numpy()), "wrong original ranks")
    return saved, z, outcome, panel["merged_family"].to_numpy(), masks, prices["depth"]


def external(name, prices, prepared):
    slots, owners, _ = v13_ko_rank_inputs.acquire(name, corrected=True)
    original = issue.inputs.slots(name)
    require(slots.select(original.columns).equals(original), "archive and literal ordering differ")
    owners = owners.sort("qid")
    measured = issue.inputs.load(name, prepared)["qid"]
    require(np.array_equal(owners["qid"].to_numpy(), np.sort(measured)), "wrong qid order")
    (module, bundle), _, weights = v13_ko_rank_inputs.readers()
    z, _ = v13_replay.score_by_owner(module, slots.drop("smiles"), bundle, weights)
    keys = MetricKeys().keys(slots["smiles"], require_cached=True)
    judge = v13_ko_rank_inputs.Judge(slots, owners, np.char.decode(keys, "ascii"))

    def outcome(score):
        return judge.grade(score).rr

    center = outcome(z).mean()
    require(abs(center - {"h1": 0.554422, "np500": 0.834846}[name]) < 0.00000051, f"wrong baseline {center}")
    return (
        slots,
        z,
        outcome,
        owners["family"].to_numpy(),
        {"all": np.ones(len(owners), bool)},
        prices["depth"][measured.argsort()],
    )


def run(name, generation, prepared, pin):
    prices = issue.read(name, generation, prepared, pin)
    slots, z, outcome, family, masks, depth = w1(prices) if name == "w1" else external(name, prices, prepared)
    masks["sparse"] = depth <= 320
    masks["dense"] = depth > 320
    model = Positions(slots, z)
    baseline = outcome(z)
    require(np.array_equal(baseline, outcome(-model.rank.astype(float))), "rank-slot control failed")
    values = {"v13": baseline}
    for tag in ("duplex", "agree"):
        raw = prices[tag].astype(np.float64)
        values[tag] = outcome(raw)
        for scale in SLOPES:
            values[f"{tag}_{scale}"] = outcome(model.adjust(raw, scale))
    pairs = [(key, "v13") for key in values if key != "v13"]
    pairs.extend([(f"agree_{s}", f"duplex_{s}") for s in SLOPES] + [("agree", "duplex")])
    if name == "w1":
        report = system_grade.intervals(family, masks, values, pairs)
    else:
        report = dict(scores={}, counts={}, contrasts={f"{a} - {b}": {} for a, b in pairs})
        for key, mask in masks.items():
            changes = np.stack([(values[a] - values[b])[mask] for a, b in pairs], axis=1)
            point, band = round_grade.intervals(family[mask], changes[:, :, None])
            report["scores"][key] = {k: float(v[mask].mean()) for k, v in values.items()}
            report["counts"][key] = dict(n=int(mask.sum()), families=len(np.unique(family[mask])))
            for i, (a, b) in enumerate(pairs):
                report["contrasts"][f"{a} - {b}"][key] = dict(
                    delta=float(changes[:, i].mean()),
                    ci95=point[i, 0].tolist(),
                    simultaneous95=band[i, 0].tolist(),
                )
    report.update(
        source=pin, code=digest(__file__), allow_promotion=False, empty_formula=int(model.fixed.sum())
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("generation", "prepared", "issue", "name"):
        p.add_argument("--" + key, required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        result = run(args.name, args.generation, args.prepared, args.issue)
    result.update(scope=scope.report(), process=usage.process())
    path = issue.fit.ROOT / f"{args.name}.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result["process"], result["scope"])
    for k in ("all", "exact", "sparse"):
        if k in result["scores"]:
            print(k, result["scores"][k])
