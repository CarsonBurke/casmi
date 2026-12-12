"""Exposed development support and ranks of issued reference measurements."""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import observed_issue_release as release
from scripts.discovery import observed_search, prospective_judge
from scripts.discovery import raw_references as issue
from scripts.discovery import raw_references_alternate as alternate
from scripts.discovery import raw_references_tokens as tokens
from scripts.discovery.refit_model_data import digest, require
from scripts.v33 import masked_policy

ROLES = (*issue.ROLES, "alternate")
CUTS = (0.0, 0.5, 0.7, 0.8, 0.9)
OUTPUT = issue.ROOT.with_name("discovery_raw_references_grade_20261212.json")


def resolve(role, ids):
    if role == "test":
        return None, dict(all=np.ones(len(ids), bool))
    if role == "history":
        from scripts.discovery.observed_issue_grade import history

        projection = observed_search.load(role, release.PINS[role][0])
        require(np.array_equal(projection.ids, ids), "crossed historical axes")
        _, cells, keys, _, _ = history(projection)
        keep = ("all", "v13_C1", "v13_C2", "c3", "np250", "outside")
        return masked_policy.as_keys(keys), {k: cells[k] for k in keep}
    require(role in ("prospective", "alternate"), "unsupported role")
    from scripts.discovery import prospective_masks

    roster = prospective_judge.attach(ids, prospective_judge.PIN)
    labels = roster["source"].to_numpy()
    masks = prospective_masks.masks(ids, prospective_judge.PIN)
    cells = {s: labels == s for s in np.unique(labels)}
    cells.update(all=np.ones(len(labels), bool), fit_clear=masks["fit_clear"])
    return masked_policy.as_keys(roster["metric_key"]), cells


def audit(x):
    """Rebuild every ordered identity before opening exposure labels."""
    for key, mask in (("order", True), ("external_order", x["external"])):
        proposed = issue.diagnostic_order({**x, "matched": x["matched"] * mask})
        require(np.array_equal(proposed, x[key]), "changed reference order")
    require(
        (x["fragment"] < 0.95).all() and (x["full"] < 0.95).all() and (abs(x["ppm"]) <= 10.0001).all(),
        "bad source or mirrored reference",
    )
    edge = np.diff(x["off"])[x["link"]]
    ranks = x["prefix"][x["link"]]
    require(not ((edge == 0) & (ranks != 0)).any(), "unoffered key in prefix")


def summary(x, truth, group, external, cut):
    n = len(x["ids"])
    owners = x["owner"]
    idx = x["external_order" if external else "order"]
    idx = idx[group[owners[idx]] & (x["fragment"][idx] >= cut)]
    freq = np.bincount(owners[idx], minlength=n)
    top = idx[np.unique(owners[idx], return_index=True)[1]]
    rank = x["prefix"][x["link"]]
    offered = np.diff(x["off"])[x["link"]] > 0
    in25 = (rank > 0) & (rank <= 25)
    rows = group[owners] & (x["fragment"] >= cut) & (x["matched"] >= 4)
    if external:
        rows &= x["external"]
    count = len(x["off"]) - 1
    # Distinct query and donor indices imply a non-sharing choice of two pairs.
    link = x["link"][rows]
    repeated = np.ones(count, bool)
    for col in ("qscan", "reference"):
        mins = np.full(count, 2**31 - 1, np.int64)
        maxes = np.full(count, -1, np.int64)
        np.minimum.at(mins, link, x[col][rows])
        np.maximum.at(maxes, link, x[col][rows])
        repeated &= mins < maxes
    report = dict(
        n=int(group.sum()),
        winners=len(top),
        ambiguous=int((freq > 1).sum()),
        repeated_winner=int(repeated[x["link"][top]].sum()),
        one_key_repeated=int(((freq[owners[top]] == 1) & repeated[x["link"][top]]).sum()),
        winner_absent=int((~offered[top]).sum()),
        winner_below128=int((offered[top] & (rank[top] == 0)).sum()),
        winner_26_128=int((rank[top] > 25).sum()),
        winner_in25=int(in25[top].sum()),
        winner_first=int((rank[top] == 1).sum()),
    )
    if truth is None:
        return report
    winner = top[x["key"][top] == truth[owners[top]]]
    correct = idx[x["key"][idx] == truth[owners[idx]]]
    report.update(
        exact=len(correct),
        winning_exact=len(winner),
        winning_wrong=len(top) - len(winner),
        exact_repeated=int(repeated[x["link"][correct]].sum()),
        winning_exact_repeated=int(repeated[x["link"][winner]].sum()),
        winning_exact_one_key_repeated=int(((freq[owners[winner]] == 1) & repeated[x["link"][winner]]).sum()),
        exact_absent=int((~offered[correct]).sum()),
        exact_below128=int((offered[correct] & (rank[correct] == 0)).sum()),
        exact_26_128=int((rank[correct] > 25).sum()),
        exact_in25=int(in25[correct].sum()),
        exact_first=int((rank[correct] == 1).sum()),
        winning_exact_missed25=int((~in25[winner]).sum()),
        winning_exact_missed128=int((rank[winner] == 0).sum()),
    )
    return report


def report(role, x):
    truth, groups = resolve(role, x["ids"])
    out = {}
    for group, mask in groups.items():
        out[group] = {}
        for policy, ext in (("open", False), ("non_enveda", True)):
            if ext and role == "alternate":
                policy = "extension"
            winner = x["external_order" if ext else "order"]
            winner = winner[mask[x["owner"][winner]]]
            top = winner[np.unique(x["owner"][winner], return_index=True)[1]]
            pick = mask[x["owner"]] & (x["external"] if ext else True)
            owners = np.unique(x["owner"][pick])
            cell = dict(
                n=int(mask.sum()),
                any=len(owners),
                selected=len(top),
                distribution=np.histogram(x["fragment"][top], bins=[0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95])[
                    0
                ].tolist(),
            )
            if truth is not None:
                exact = pick & (x["key"] == truth[x["owner"]])
                cell["any_exact"] = len(np.unique(x["owner"][exact]))
                if role == "history" and group in ("v13_C2", "c3"):
                    require(cell["any_exact"] == 0, "masked identity reached reader")
                if role == "prospective":
                    require(cell["any_exact"] == 0, "FIT-only exposure")
            cell["cut"] = {f"{v:.2f}": summary(x, truth, mask, ext, v) for v in CUTS}
            out[group][policy] = cell
    return out


def check_alternate(x):
    """Independently verify the owner's global veto and native recording address."""
    from scripts.discovery import panel_spectra
    from scripts.discovery import raw_references_library as source

    path = alternate.DENY.with_name("discovery_prospective_c1_cover_20261212.npy")
    pin = "2e484b9a972cab4c1a6080dd8deb151d53347c0f9220fe4773c9e246c9e00fac"
    owner_veto = np.load(source._bound(path, pin), allow_pickle=False)
    scans = np.load(source._bound(alternate.DENY, alternate.DENY_SHA), allow_pickle=False)
    ext = np.load(source._bound(alternate.DENY_EXT, alternate.DENY_EXT_SHA), allow_pickle=False)
    r = x["reference"]
    require(
        (r >= 0).all() and not scans[r].any() and np.array_equal(x["external"], ~ext[r]),
        "disallowed acquisition",
    )
    unique = np.unique(r.astype(np.uint32))
    meta = (
        pl.scan_parquet(source._bound(panel_spectra.LIBRARY / "meta.parquet", panel_spectra.LIBRARY_META))
        .with_row_index("record")
        .filter(pl.col("record").is_in(pl.Series(unique).implode()))
        .select("mol_id", "lib", "record")
        .collect()
    )
    require(
        len(meta) == len(unique)
        and not owner_veto[meta["mol_id"].to_numpy()].any()
        and all(not any(k in name.lower() for k in alternate.NEVER) for name in meta["lib"].unique()),
        "disallowed owner or source",
    )


def grade(pin):
    scope = usage.Scope()
    views = {k: issue.load(k, alternate.BASE) for k in issue.ROLES}
    views["alternate"] = alternate.load(pin)
    check_alternate(views["alternate"])
    require(np.array_equal(views["prospective"]["ids"], views["alternate"]["ids"]), "changed owner axis")
    for role, x in views.items():
        audit(x)
        tokens.view(x, pin if role == "alternate" else alternate.BASE)
    report_by_role = {k: report(k, x) for k, x in views.items()}
    for role, table in report_by_role.items():
        for key, cell in table.items():
            print(role, key, cell["open"]["cut"]["0.70"])
    doc = dict(
        pin=pin,
        base=alternate.BASE,
        producer=digest(__file__),
        roles=report_by_role,
        bins=[0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95],
        usage=usage.process(),
        scope=scope.report(),
    )
    with OUTPUT.open("x") as stream:
        json.dump(doc, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(digest(OUTPUT), usage.process(), scope.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    grade(parser.parse_args().pin)
