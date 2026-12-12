"""Compare signed deployment and menu aggregates. No masks, owner rows or grades."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("data/tmp/discovery_system_supply_20261211")
PINS = {
    "parent": (
        "parent_rank",
        "issued/issue.json",
        "5c5fb4324aab4100d36f495f120f22de1a37e2a39a0736c095482163421fe8df",
    ),
    "site": (
        "attachment_apply",
        "issued/issue.json",
        "e500d0bdce24f26b3590cf572976a2a6431a74d69d85efb63484b8e7fee2c677",
    ),
    "mixed": (
        "cross_source",
        "mixed/issued/issue.json",
        "434528a90c19988514d5cd74ffbd823b43f5af309b5ffbd9109be225d47b41c6",
    ),
    "fit": ("assembly_rank", "fit.json", "d20e61f86c286187054d47ad1a2717da4a5c50c7f4180c5db0f8b1ff55ce901e"),
    "issue": (
        "assembly_rank",
        "issued/issue.json",
        "69120dfccadd10a285e09c08fb37ae03c535bbb547afdf23f5df05e3ffd8153d",
    ),
    "system_donors": (
        "system_donors",
        "release.json",
        "63d2ead3ec12c34a8ccab1a0f992de1dfd257d17b689feb4d0439a460d1ffe77",
    ),
    "system_measured": (
        "system_measured",
        "release.json",
        "cf60fa59c2ca578ddce4bcf4f31038a4d436fc0991d2c0b029f9160f1e46f5bd",
    ),
    "system_pure": (
        "system_pure",
        "release.json",
        "9d1230ee529c6b486378c8125619207e3f4869829004b9ea19fe9e7a7fd73856",
    ),
    "system_mixed": (
        "system_mixed",
        "release.json",
        "55b869fe421ab55d8a84b9e5960945a224fc4bc12ab32ff51ec48916cec77703",
    ),
    "system_fit": (
        "system_assembly",
        "fit.json",
        "97abafa2c4f6d92555ffa37b9c3b5a9f33afe86d6178e7a1eebf2d08fdc51c6c",
    ),
    "system_issue": (
        "system_assembly",
        "scores.json",
        "75028e07719613e1c9baeea9443eb10b45df7ddd32978143662b89960d8554a5",
    ),
    "system_top": (
        "system_assembly",
        "release.json",
        "68b5762e02c85503edff835e8d1e3839ea097fdc81300be49907f4ea7c65b5d9",
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def published():
    result = {}
    for name, (experiment, filename, sha) in PINS.items():
        path = ROOT.parent / f"discovery_{experiment}_20261211" / filename
        require(path.suffix == ".json", "aggregate metadata only")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == sha, f"changed {name} summary")
        result[name] = json.loads(data)
    return result


def group(recipients, bank, mixed, stats):
    require(bank["queries"] == recipients > 0, "changed recipient count")
    require(bank["fit"]["measured.npz"] == mixed["signal"], "different measured inventories")
    return dict(
        n=recipients,
        donors=mixed["fit"],
        measured=bank["parts"],
        expanded=mixed["parts"],
        supervised=stats["owners"],
        formulas=stats["formulas"],
        contrasts=stats["rivals"],
    )


def deployments(data):
    parent, site, mixed, issued, trained = (data[k] for k in ("parent", "site", "mixed", "issue", "fit"))
    require(
        issued["train"] == PINS["fit"][2]
        and parent["release"] == mixed["cohort"] == site["release"] == issued["release"]
        and parent["masks"] == mixed["domains"] == trained["domains"]
        and site["parent"] == PINS["parent"][2],
        "changed historical projection",
    )
    historical, fingerprints = {}, {}
    # Measured and mixed registries use lexicographic mask order. Fit rows use the model index.
    for bank, sites, view in zip(
        parent["groups"], site["groups"], mixed["outputs"]["matched"]["views"], strict=True
    ):
        i = bank["index"]
        stats, issue = trained["stats"][i], issued["logs"][i]
        require(
            i == issue["index"] == sites["index"]
            and i not in historical
            and bank["owners"] == view["fit"]
            and bank["fit"] == sites["fit"]
            and issue["queries"] == view["n"]
            and stats["owners"] == issue["owners"],
            "misaligned historical inventory",
        )
        historical[i] = group(view["n"], bank, view, stats)
        fingerprints[i] = (bank["fit"], sites["site"], view["dictionary"])
    require(sorted(historical) == list(range(32)), "historical masks")
    donor, measured, extended, fit = (data["system_" + k] for k in ("donors", "measured", "mixed", "fit"))
    require(
        fit["training"] == PINS["fit"][2]
        and fit["issue"] == PINS["issue"][2]
        and extended["original"] == PINS["mixed"][2]
        and measured["historical"] == PINS["site"][2]
        and fit["historical"] == donor["historical"]
        and fit["queries"] == donor["per_group"]
        and measured["masks"] == extended["donors"] == fit["masks"] == PINS["system_donors"][2],
        "changed system binding",
    )
    system = {}
    for g, (idx, bank, view) in enumerate(
        zip(fit["historical"], measured["groups"], extended["views"], strict=True)
    ):
        n = fit["queries"][g]
        require(
            g == bank["group"] == view["group"]
            and bank["index"] == idx
            and bank["donors"] == view["fit"] == donor["retained"][g]
            and n == view["queries"]
            and view["matched"] == (idx >= 0),
            "misaligned system inventory",
        )
        key = idx if idx >= 0 else f"new_{g}"
        require(key not in system, "duplicate deployment")
        if idx >= 0:
            require(fingerprints[idx] == (bank["fit"], bank["site"], view["dictionary"]), "historical drift")
            stats = trained["stats"][idx]
        else:
            stats = fit["unseen"][str(g)]
        system[key] = group(n, bank, view, stats)
        if idx >= 0:
            require(system[key] == dict(historical[idx], n=n), "changed shared supply")
    require(len(system) == 8 and len(historical.keys() & system.keys()) == 6, "changed deployment count")
    return historical, system


def summarize(rows):
    """Recipient-weighted exposure, never pooled across vetoes."""
    require(rows and all(row["n"] > 0 for row in rows.values()), "empty deployment")
    total = sum(row["n"] for row in rows.values())
    means = {
        key: sum(row["n"] * row[key] for row in rows.values()) / total
        for key in next(iter(rows.values()))
        if key != "n"
    }
    return dict(
        groups=len(rows),
        recipients=total,
        effective_groups=total**2 / sum(row["n"] ** 2 for row in rows.values()),
        largest_share=max(row["n"] for row in rows.values()) / total,
        means=means,
    )


def compare(old, new):
    common = old.keys() & new.keys()
    out = {}
    for k, rows in (("earlier", old), ("current", new)):
        out[k] = dict(
            all=summarize(rows),
            shared=summarize({i: v for i, v in rows.items() if i in common}),
            exclusive=summarize({i: v for i, v in rows.items() if i not in common}),
        )
    earlier, current = out["earlier"]["all"], out["current"]["all"]
    out["common_mass"] = sum(
        min(old[k]["n"] / earlier["recipients"], new[k]["n"] / current["recipients"]) for k in common
    )
    out["relative_change"] = {k: current["means"][k] / val - 1 for k, val in earlier["means"].items()}
    return out


def supply(data):
    pure, mixed, current, prefix = (data["system_" + k] for k in ("pure", "mixed", "issue", "top"))
    require(
        current["fit"] == PINS["system_fit"][2]
        and prefix["scores"] == PINS["system_issue"][2]
        and current["prefix"] == prefix["keyed"] == prefix["slots"]
        and current["query"] == prefix["query"] == pure["query"] == mixed["queries"]
        and current["masks"] == prefix["masks"] == pure["masks"] == mixed["donors"]
        and pure["primitives"] == pure["replay"]["primitives"]
        and pure["policy"] == pure["replay"]["policy"],
        "changed menu binding",
    )
    old, new = deployments(data)
    result = compare(old, new)
    for name, primitive, cross, site, graphs, n in (
        (
            "earlier",
            pure["replay"],
            data["mixed"]["outputs"]["matched"],
            data["site"]["summary"]["query"]["totals"],
            data["issue"]["arms"]["query"]["proposals"],
            739,
        ),
        (
            "current",
            pure,
            mixed["counts"],
            data["system_measured"]["summary"]["counts"],
            current["candidates"],
            845,
        ),
    ):
        require(result[name]["all"]["recipients"] == primitive["owners"] == n, "changed population")
        result[name]["menu"] = dict(
            pure_nonempty=primitive["reached"],
            pure_slots=primitive["slots"],
            pure_routes_per_recipient=primitive["legal_count"] / n,
            mixed_routes_per_recipient=cross["routes"] / n,
            top25_bridge_routes_per_recipient=site["leaders"] / n,
            graphs_per_recipient=graphs / n,
            graphs=graphs,
        )
    measured = data["system_measured"]["summary"]
    occupied = (
        sum(measured[k]["slots"] for k in ("parent", "site")) + pure["slots"] + mixed["counts"]["occupied"]
    )
    result["current"]["menu"].update(
        raw_slots=occupied,
        repeated_slots=occupied - current["candidates"],
        final_slots=current["prefix"],
        nonempty=current["offered"],
    )
    return result


def main():
    from casmi import receipt, usage

    require(not ROOT.exists(), "published supply summary")
    with usage.Scope() as scope:
        answer = supply(published())
    report = dict(
        aggregate=answer,
        pins=PINS,
        script=receipt.file_digest(Path(__file__)),
        usage=scope.report(),
        process=usage.process(),
        allow_promotion=False,
    )
    ROOT.mkdir()
    receipt.write(ROOT / "report.json", report)
    print(json.dumps(answer, indent=2))
    print(receipt.file_digest(ROOT / "report.json"), report["process"])


if __name__ == "__main__":
    main()
