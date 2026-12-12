"""Post-lock grades for factual and shuffled spectra on one compact held source."""

import hashlib
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import chem, receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import generated_competition as model
from scripts.discovery import generated_competition_bank as bank
from scripts.discovery import generated_competition_fit as fit
from scripts.discovery import generated_competition_judge as judge
from scripts.discovery import generated_competition_run as run
from scripts.discovery.assembly_rank_evidence import measurements
from scripts.discovery.far_proposer_grammar import FIT, OWNER_SHA, require, sha

ISSUE = "424d8be1a5ca88361b2911cff965cd2c60f320fe114f03ae06bb5a2f40316d23"
OUT = fit.ROOT / "grade.json"


def formula(code):
    """Exact elemental atom counts including implicit hydrogen, and formal charge."""
    words = np.frombuffer(code, "<u4")
    n = int(words[0])
    atoms = words[1 : 1 + n]
    counts = np.bincount(atoms & 15, minlength=len(chem.ELEMENTS))
    counts[1] += int(((atoms >> 4) & 15).sum())
    charge = int(((atoms >> 8) & 63).sum()) - 16 * n
    return counts.astype("<u2").tobytes(), charge


def target_graphs(graphs, roles, masks, table):
    ids = pl.Series("molecule_id", roles.owner[masks["held"]])
    frame = (
        pl.scan_parquet(checked(FIT / "owners.parquet", OWNER_SHA))
        .filter(pl.col("molecule_id").is_in(ids.implode()))
        .select("molecule_id", "smiles", "truth_key")
        .collect()
    )
    require(frame["molecule_id"].equals(ids), "wrong target role")
    existing = table.filter(pl.col("smiles").is_in(frame["smiles"].implode()))
    graphs.update(bank.lookup(existing))
    needed = sorted(set(frame["smiles"]) - set(graphs))
    if needed:
        extra, _ = bank.project.project(pl.Series("smiles", needed, dtype=pl.String))
        graphs.update(bank.lookup(extra))
    model.validate_graphs(graphs)
    return frame["smiles"].to_list(), frame["truth_key"].to_numpy().astype("U").tolist()


def contact(targets, graphs, offers, masks, r, table):
    """A post-lock upper bound on target overlap with generated training rivals.

    Only existing skeleton rows for the exact menus are read. No additional
    canonicalization or held-role pruning.
    """
    rows = offers.filter(pl.Series(masks["fit"][masks["ordinals"]]))
    eligible = bank.drawings(rows)
    codes = {
        name: (code, None)
        for name, code in table.filter(pl.col("smiles").is_in(eligible.implode()))
        .select("smiles", "code")
        .iter_rows()
    }
    competitors = set(
        chain.from_iterable(
            fit.training_menu(streams, codes) for streams in rows.select(*model.ROLES).iter_rows()
        )
    )
    _, truth, _ = bank.authorized_endpoints(masks, r)
    names = pl.Series("smiles", sorted(set(targets) | set(truth.values()) | competitors), dtype=pl.String)
    values = dict(chem.Skeletons().held(names).iter_rows())
    require(len(values) == len(names) and all(values.values()), "missing cached skeleton")
    require(
        {values[s] for s in targets}.isdisjoint(values[s] for s in truth.values()),
        "held skeleton reused for supervision",
    )
    skeletons = {values[s] for s in competitors}
    same = {codes[s][0] for s in competitors}
    return {
        "measured": 0,
        "possible_generated": sum(values[s] in skeletons for s in targets),
        "identical_generated": sum(graphs[s][0] in same for s in targets),
    }


def uncentered(raw):
    a = np.asarray(raw, float).reshape(-1, len(model.MODELS))
    require(np.isfinite(a).all(), "invalid physical rows")
    return a


def policies(prior, raw):
    physical = uncentered(raw)
    if len(physical):
        physical = physical - np.median(physical, axis=0)
    scores = {key: x for key, x in zip(model.MODELS, physical.T, strict=True)}
    if prior is None:
        return scores
    prior = np.asarray(prior, float)
    require(prior.shape == (len(physical),), "misaligned proposal scores")
    return {"graph": prior, **{f"joint_{k}": prior + 0.5 * v for k, v in scores.items()}, **scores}


def augmented(names, keys, common, raw, target, tkey, target_logit):
    """Diagnostic choice. Replace all existing positive aliases by one measured answer.

    No route-vote prior is defined for an insertion. Restore the same digest
    tie order as an actual graph nomination, regardless of label position.
    """
    keep = np.flatnonzero(np.asarray(keys, object) != tkey)
    candidates = [names[i] for i in keep] + [target]
    require(len(set(candidates)) == len(candidates), "truth failed canonical match")
    order = sorted(
        range(len(candidates)),
        key=lambda i: (hashlib.blake2b(candidates[i].encode(), digest_size=8).digest(), candidates[i]),
    )
    tag = np.array([keys[i] for i in keep] + [tkey], object)[order]
    same = np.r_[common[keep], True][order]
    values = np.vstack([uncentered(raw)[keep], target_logit])[order]
    return tag == tkey, same, tag, values


def read_one(names, prior, raw, tags, common, target, tkey, target_logit):
    truth = np.asarray(tags, object) == tkey
    raw_read = {
        name: judge.metrics(scores, truth, common, tags) for name, scores in policies(prior, raw).items()
    }
    positive, same, keys, injected = augmented(names, tags, common, raw, target, tkey, target_logit)
    conditional = {
        name: judge.metrics(scores, positive, same, keys) for name, scores in policies(None, injected).items()
    }
    return {"raw": raw_read, "conditional": conditional}


def grouped(records):
    return {
        mode: {
            policy: {
                field: np.asarray([row[mode][policy][field] for row in records], float) for field in values
            }
            for policy, values in policies.items()
        }
        for mode, policies in records[0].items()
    }


def grade(views, scans, graphs, beta, masks, r):
    roster = bank.load(fit.BANK)
    targets, truth_keys = target_graphs(graphs, r, masks, roster[3])
    names = views["real"]["names"].to_list()
    tags = fit.canonical(names, targets, truth_keys)
    overlap = contact(targets, graphs, *roster)
    del roster
    common = []
    support = Counter()
    for options, keys, target, key in zip(names, tags, targets, truth_keys, strict=True):
        ref = graphs[target][0]
        require(
            all(k == key or graphs[s][0] != ref for s, k in zip(options, keys, strict=True)),
            "missed drawing match",
        )
        f = formula(ref)
        same = np.array([formula(graphs[s][0]) == f for s in options], bool)
        common.append(same)
        positive = np.asarray(keys, object) == key
        support["available"] += int(positive.any())
        support["formula_available"] += int(same.any())
        support["same_formula_rival"] += int((same & ~positive).any())
        support["off_formula_positive"] += int((~same & positive).any())
        support["positive_aliases"] += int(positive.sum())
        support["duplicate_rivals"] += sum(n - 1 for k, n in Counter(keys).items() if k and k != key)
    arms = {}
    for arm, spectra in zip(run.ARMS, (scans, run.release.negative(scans)), strict=True):
        records = []
        for row, keys, match, target, key, obs in zip(
            views[arm].iter_rows(),
            tags,
            common,
            targets,
            truth_keys,
            spectra.partition_by("molecule_id", maintain_order=True),
            strict=True,
        ):
            logit = (model.design([target], graphs, measurements(obs)) @ beta.T)[0]
            for j, name in enumerate(row[0]):
                if graphs[target][0] == graphs[name][0]:
                    require(
                        np.allclose(row[2][j], logit, atol=1e-10, rtol=1e-10),
                        "identical target changed evidence",
                    )
            records.append(read_one(*row, keys, match, target, key, logit))
        arms[arm] = grouped(records)
    isomer = np.array(
        [
            (same & (np.asarray(keys, object) != t)).any()
            for same, keys, t in zip(common, tags, truth_keys, strict=True)
        ]
    )
    return summarize(arms, r.family[masks["held"]], isomer), dict(support), overlap


def summarize(arms, family, isomer):
    graph = arms["real"]["raw"]["graph"]
    reachable = graph["reachable"].astype(bool)
    masks = {
        "all": np.ones(len(family), bool),
        "reached": reachable,
        "absent": ~reachable,
        "formula": graph["formula_reach"].astype(bool),
        "isomer": isomer,
        "contested_truth": reachable & isomer,
    }
    result = {"n": {k: int(v.sum()) for k, v in masks.items()}, "scores": {}, "contrasts": {}}
    for arm, modes in arms.items():
        metrics = {}
        for mode, policies in modes.items():
            metrics[mode] = {}
            for name, data in policies.items():
                row = {
                    "rr": float(data["rr"].mean()),
                    "hit": float(data["hit"].sum()),
                    "paid_rr": float(data["paid_rr"].mean()),
                    "formula_hit": int(data["formula_hit"].sum()),
                }
                row.update(
                    {f"within_{k}": float(data["within_rr"][m].mean()) for k, m in masks.items() if m.any()}
                )
                row.update({f"rr_{k}": float(data["rr"][m].mean()) for k, m in masks.items() if m.any()})
                metrics[mode][name] = row
        result["scores"][arm] = metrics
    result["intensity"] = {
        mode: {
            name: judge.paired(data["rr"] - arms["permuted"][mode][name]["rr"], family)
            for name, data in policies.items()
        }
        for mode, policies in arms["real"].items()
    }
    for mode, a, b in [
        ("raw", "joint_generated", "joint_measured"),
        ("raw", "joint_expanded", "joint_measured"),
        ("raw", "joint_geometry", "graph"),
        ("raw", "joint_measured", "graph"),
        ("raw", "joint_expanded", "joint_geometry"),
        ("raw", "generated", "measured"),
        ("conditional", "generated", "measured"),
        ("conditional", "expanded", "measured"),
        ("conditional", "expanded", "geometry"),
    ]:
        key = f"{mode}_{a}_vs_{b}"
        change = {}
        for arm, modes in arms.items():
            x, y = modes[mode][a], modes[mode][b]
            change[arm] = {}
            for field in ("rr", "hit", "formula_hit", "within_rr"):
                delta = x[field] - y[field]
                for k, mask in masks.items():
                    if (
                        k == "all" or field == "within_rr" or field == "rr" and k in ("reached", "absent")
                    ) and mask.any():
                        change[arm][f"{field}_{k}"] = judge.paired(delta[mask], family[mask])
            change[arm].update(
                wins=int((x["rr"] > y["rr"]).sum()),
                losses=int((x["rr"] < y["rr"]).sum()),
                new=int(((x["hit"] > 0) & (y["hit"] == 0)).sum()),
                removed=int(((x["hit"] == 0) & (y["hit"] > 0)).sum()),
            )
        effects = [arms[arm][mode][a]["rr"] - arms[arm][mode][b]["rr"] for arm in run.ARMS]
        change["intensity_interaction"] = judge.paired(effects[0] - effects[1], family)
        result["contrasts"][key] = change
    return result


def main():
    require(not OUT.exists(), "grade already present")
    scope = usage.Scope()
    with threadpool_limits(1):
        data = run.lock(ISSUE)
        result, support, contact = grade(*data)
    doc = {
        "issue": ISSUE,
        "source": {
            p.name: sha(p)
            for p in [Path(__file__), Path(judge.__file__), Path(run.__file__), Path(judge.metric.__file__)]
        },
        "support": support,
        "contact": contact,
        **result,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(OUT, doc)
    print(
        sha(OUT),
        doc["support"],
        doc["contact"],
        doc["scores"]["real"],
        doc["contrasts"]["raw_joint_generated_vs_joint_measured"],
        doc["usage"],
        doc["process"],
    )


if __name__ == "__main__":
    main()
