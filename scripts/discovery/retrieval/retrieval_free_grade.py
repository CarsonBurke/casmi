"""Measure free ion supervision at fixed source and formula positions."""

import argparse
import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import MetricKeys
from casmi.eval.transfer import checked
from scripts.discovery import retrieval_agree_grade as old
from scripts.discovery import retrieval_free_issue as issue
from scripts.discovery import round_grade, system_grade, v13_ko_rank_inputs, v13_scalar_audit
from scripts.discovery.refit_model_data import digest, require
from scripts.kaggle import v13_replay


def panel(name, prices):
    if name == "w1":
        archive = issue.previous.previous.drawings
        ids, axis, _, _ = archive.axes()
        slots = (
            pl.scan_parquet(checked(archive.archive.ROOT / "v13_slates.parquet", archive.archive.SLATES))
            .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(axis["qid"].unique().implode()))
            .select("qid", "ik14", "member", "written", "formula", "score", "mk")
            .collect()
        )
        require(slots.select("qid", "ik14").equals(axis.select("qid", "ik14")), "W1 price axis drift")
        owners = v13_scalar_audit.align(ids)
        labels = owners.select("qid", "truth_key")
        masks = {k: v for k, v in v13_scalar_audit.cells(owners).items() if v.any()}
        family = owners["merged_family"].to_numpy()
        depth = prices["depth"]
        z = slots["score"].to_numpy()
        canonical = slots["mk"].to_numpy()
    else:
        slots, owners, _ = v13_ko_rank_inputs.acquire(name, corrected=True)
        original = issue.previous.inputs.slots(name)
        require(slots.select(original.columns).equals(original), "literal order drift")
        owners = owners.sort("qid")
        labels = owners.select("qid", "truth_key")
        measured = issue.previous.inputs.load(name, issue.prior.PREPARED)["qid"]
        require(np.array_equal(labels["qid"], np.sort(measured)), "price depth axis drift")
        depth = prices["depth"][measured.argsort()]
        family = owners["family"].to_numpy()
        masks = {"all": np.ones(len(owners), bool)}
        (module, bundle), _, weights = v13_ko_rank_inputs.readers()
        z, _ = v13_replay.score_by_owner(module, slots.drop("smiles"), bundle, weights)
        canonical = np.char.decode(MetricKeys().keys(slots["smiles"], require_cached=True), "ascii")
    masks.update(sparse=depth <= 320, dense=depth > 320)
    index = slots.select("qid").join(
        labels.with_row_index("owner"), on="qid", how="left", validate="m:1", maintain_order="left"
    )
    require(index["owner"].null_count() == 0 and len(z) == len(prices["free"]), "unknown owner")
    match = canonical == index["truth_key"].to_numpy()
    owner = index["owner"].to_numpy()
    member = (slots["member"] & ~slots["written"]).to_numpy()
    listed = np.zeros(len(owners), bool)
    listed[owner[match & member]] = True
    masks["listed_hit"] = listed
    tie = slots["ik14"].to_numpy().astype("S14")

    def outcome(score, listed_only=False):
        rows = np.flatnonzero(member) if listed_only else np.arange(len(owner))
        ordered = rows[np.lexsort((tie[rows], -score[rows], owner[rows]))]
        if name != "w1":
            keep = (
                pl.DataFrame(dict(owner=owner[ordered], key=canonical[ordered]))
                .with_row_index("i")
                .unique(["owner", "key"], keep="first", maintain_order=True)["i"]
                .to_numpy()
            )
            ordered = ordered[keep]
        counts = np.bincount(owner[ordered], minlength=len(owners))
        starts = counts.cumsum() - counts
        pos = np.flatnonzero(match[ordered])
        ix = owner[ordered[pos]]
        require(len(ix) == len(np.unique(ix)), "nonunique answer")
        rank = 1 + pos - starts[ix]
        result = np.zeros(len(owners))
        result[ix] = np.where(rank <= 25, 1 / rank, 0.0)
        return result

    baseline = outcome(z)
    if name == "w1":
        require(np.array_equal(baseline, owners["v13_raw_window"].to_numpy()), "original W1")
    else:
        require(abs(baseline.mean() - {"h1": 0.554422, "np500": 0.834846}[name]) < 5.1e-7, "original v13")
        judge = v13_ko_rank_inputs.Judge(slots, labels, canonical)
        require(np.array_equal(judge.grade(z).rr, baseline), "changed historical rankings")
    return slots, z, outcome, family, masks, member


def source_positions(slots, z, member):
    require(not slots["formula"].fill_null("").eq("").any(), "unknown formula")
    grouped = slots.with_columns(
        pl.concat_str("formula", pl.Series(member).cast(pl.String), separator="|").alias("formula")
    )
    return old.Positions(grouped, z)


def run(name, generation, pin):
    prices = issue.read(name, generation, pin)
    slots, z, outcome, family, masks, member = panel(name, prices)
    source = source_positions(slots, z, member)
    formula = old.Positions(slots, z)
    baseline = outcome(z)
    require(np.array_equal(outcome(source.adjust(prices["free"], 0)), baseline), "incorrect source control")
    values = {"v13": baseline, "listed_v13": outcome(z, True)}
    for tag in ("duplex", "agree", "free"):
        raw = prices[tag].astype(float)
        values[tag] = outcome(raw)
        values["listed_" + tag] = outcome(raw, True)
        for slope in old.SLOPES:
            values[f"formula_{tag}_{slope}"] = outcome(formula.adjust(raw, slope))
            values[f"{tag}_{slope}"] = outcome(source.adjust(raw, slope))
    pairs = [(k, "v13") for k in values if not k.startswith("listed_") and k != "v13"]
    for other in ("duplex", "agree"):
        pairs.extend([(x, x.replace("free", other)) for x in values if "free" in x])
    pairs.append(("listed_free", "listed_v13"))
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
    report.update(source=pin, code=digest(__file__), allow_promotion=False, listed_slots=int(member.sum()))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("generation", "issue", "name"):
        p.add_argument("--" + key, required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        result = run(args.name, args.generation, args.issue)
    result.update(scope=scope.report(), process=usage.process())
    path = issue.fit.ROOT / f"{args.name}.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result["process"], result["scope"])
    for k in ("all", "exact", "sparse"):
        if k in result["scores"]:
            print(k, result["scores"][k])
