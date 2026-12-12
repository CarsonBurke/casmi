"""Paired blind Writer V5 reach and rank on the fixed development roster.

Resolve and interleave the two emissions before opening the answer ledger.
Only aggregate statistics leave the judge. Promotion is disabled.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery import c3_survival
from scripts.discovery import historical_exposure_stats as history
from scripts.discovery import system_grade as grade
from scripts.discovery import system_reach as archive
from scripts.discovery.resolve_blind import COLUMNS, composition
from scripts.discovery.writer_offers import DATA, PINS, W1
from scripts.v33.masked_policy import opaque

OUTPUT = DATA / "tmp/discovery_free_writer_20261211"
ARMS = ("native", "free")
DRAWS = np.array([160, 64, 32])
FIRST = DRAWS.cumsum() - DRAWS
BASELINES = ("search", "retained", "historical_union", "direct25")
WIDTHS = (1, 4, 8, 16)


def menus(routes, n):
    table = routes.sort("qid", "route")
    require(
        table["qid"].dtype.is_integer()
        and table["route"].dtype.is_integer()
        and np.array_equal(table["qid"], np.repeat(np.arange(n), 3))
        and np.array_equal(table["route"], np.tile(np.arange(3), n))
        and np.array_equal(table["planned_draws"], np.tile(DRAWS, n)),
        "changed formula route axis or draw allocation",
    )
    return table["formula"].to_numpy().reshape(n, 3)


def prefix(ids, menu, tables, half=False):
    """Authenticate the visible ordering and costs independently of answer identity."""
    suffix = "128" if half else ""
    cap = 8 if half else 16
    counts, offers, origins = (tables[name + suffix] for name in ("counts", "offers", "origins"))
    require(
        dict(counts.schema) == {"molecule_id": pl.String, "count": pl.UInt16}
        and np.array_equal(counts["molecule_id"], ids)
        and not counts["count"].null_count()
        and counts["count"].max() <= cap,
        "wrong response roster or counts",
    )
    size = counts["count"].to_numpy().astype(int)
    owner = np.repeat(np.arange(len(ids)), size)
    rank = np.arange(1, len(owner) + 1) - np.repeat(size.cumsum() - size, size)
    require(
        dict(offers.schema) == COLUMNS
        and not any(offers.null_count().row(0))
        and np.array_equal(offers["molecule_id"], ids[owner])
        and np.array_equal(offers["rank"], rank)
        and offers["metric_key"].str.contains("^[A-Z]{14}$").all()
        and not offers.select("molecule_id", "metric_key").is_duplicated().any(),
        "invalid canonical key, owner or rank",
    )
    require(
        set(origins.columns) == {"molecule_id", "rank", "draw", "route", "route_draw", "score_cond"}
        and origins.select("molecule_id", "rank").equals(offers.select("molecule_id", "rank"))
        and not any(origins.null_count().row(0))
        and all(origins[k].dtype.is_integer() for k in ("route", "draw", "route_draw"))
        and origins["score_cond"].dtype == pl.Float32
        and origins["score_cond"].is_finite().all(),
        "invalid origin records",
    )
    route, draw, local = (origins[k].to_numpy().astype(int) for k in ("route", "draw", "route_draw"))
    score = origins["score_cond"].to_numpy()
    require(
        ((route >= 0) & (route < 3)).all()
        and np.array_equal(draw, FIRST[route] + local)
        and ((local >= 0) & (local < (DRAWS // (2 if half else 1))[route])).all()
        and not origins.select("molecule_id", "draw").is_duplicated().any(),
        "invalid per-route draw budget",
    )
    require(
        np.array_equal(np.lexsort((draw, -score, owner)), np.arange(len(owner))),
        "non-native order",
    )
    for given, requested in zip(offers["formula"], menu[owner, route], strict=True):
        require(
            requested and composition(given) and composition(given) == composition(requested),
            "incompatible emitted formula",
        )
    result = np.full((len(ids), cap), "", dtype="U14")
    result[owner, rank - 1] = offers["metric_key"].to_numpy()
    return result


def interleave(native, free):
    """Take the first occurrence in the fixed alternating order. Never refill beyond K8."""
    require(native.shape == free.shape and native.ndim == 2 and native.shape[1] == 8, "wrong half budget")
    merged = np.full((len(native), 16), "", dtype="U14")
    for i, row in enumerate(np.stack((native, free), axis=-1).reshape(len(native), 16)):
        keys = list(dict.fromkeys(k for k in row if k))
        merged[i, : len(keys)] = keys
    return merged


def matched_budget(tables):
    """The two frontiers must agree on every mutually visible winning draw."""

    def frontiers(suffix):
        rows = {}
        z = tables["origins" + suffix].select("molecule_id", "score_cond", "draw", "route", "route_draw")
        for (q, score, draw, route, local), key in zip(
            z.iter_rows(), tables["offers" + suffix]["metric_key"], strict=True
        ):
            rows.setdefault(q, {})[key] = ((-score, draw), local < DRAWS[route] // 2)
        return rows

    large, small = frontiers(""), frontiers("128")
    for owner in large.keys() | small.keys():
        full, half = large.get(owner, {}), small.get(owner, {})
        full_cut = max(v[0] for v in full.values()) if len(full) == 16 else (np.inf, np.inf)
        half_cut = max(v[0] for v in half.values()) if len(half) == 8 else (np.inf, np.inf)
        for key, (order, eligible) in full.items():
            if eligible and order <= half_cut:
                require(key in half and half[key][0] == order, "lost a visible full-budget winner")
        for key, (order, _) in half.items():
            if key in full:
                require(full[key][0] <= order, "better half-budget draw missing in full")
            else:
                require(order > full_cut, "half winner missing above the full cutoff")


def blind(uid, issued):
    require(set(issued) == set(ARMS), "wrong treatment pair")
    ids = np.array([opaque(u) for u in uid])
    require(len(np.unique(ids)) == len(uid), "ambiguous opaque owner")
    restore = np.argsort(np.argsort(ids))
    ids.sort()
    full, half, menu = {}, {}, {}
    for arm, tables in issued.items():
        routes = menus(tables["routes"], len(uid))
        full[arm] = prefix(ids, routes, tables)[restore]
        half[arm] = prefix(ids, routes, tables, True)[restore]
        matched_budget(tables)
        menu[arm] = routes[restore]
    full["mix"] = interleave(**half)
    return full, menu


def ledger(uid):
    cols = ["uid", "qid", "truth_key", "pool", "masked_c3", "merged_family", "v13_cls", "v13_writer_only"]
    p = pl.read_parquet(checked(history.ROOT / "ledger.parquet", history.SHA), columns=cols).sort("uid")
    masked = p["masked_c3"].to_numpy()
    cls = p["v13_cls"].to_numpy()
    pool = p["pool"].to_numpy()
    cells = {
        "v13_C1C2": ~masked,
        "c3": masked,
        "NP97": masked & (pool == "np"),
        "e180": masked & (pool == "e180"),
        "v13_C1": cls == "C1",
        "v13_C2": cls == "C2",
        "np_members": ~masked & (pool == "np"),
        "other_members": ~masked & (pool != "np"),
    }
    require(
        np.array_equal(p["uid"], uid)
        and p["truth_key"].n_unique() == 845
        and p["merged_family"].n_unique() == 581
        and np.array_equal(masked, cls == "C3")
        and [int(m.sum()) for m in cells.values()] == [607, 238, 97, 141, 48, 559, 99, 508],
        "development population mismatch",
    )
    cells["v13_writer_only_c3"] = masked & p["v13_writer_only"].to_numpy().astype(bool)
    # Use the signed W1 formulas for the exact registered qids only. Never read spectra.
    w1 = (
        pl.scan_parquet(checked(DATA / W1, PINS[W1]))
        .with_row_index("qid")
        .filter(pl.col("qid").is_in(p["qid"].cast(pl.UInt32).implode()))
        .select("qid", "mol_id", "formula")
        .collect()
        .sort("qid")
    )
    ordered = w1[np.argsort(np.argsort(p["qid"].to_numpy()))]
    require(
        np.array_equal(ordered["qid"], p["qid"])
        and np.array_equal(ordered["mol_id"], [int(u.split(":")[1]) for u in uid]),
        "formula owner drift",
    )
    return p["truth_key"].to_numpy(), ordered["formula"].to_numpy(), p["merged_family"].to_numpy(), cells


def lookup(uid, union, truth, proposals):
    """Join on (owner, canonical key), including a single truth probe per owner."""
    matrix = np.column_stack([truth, *proposals.values()])
    owners, positions = np.nonzero(matrix != "")
    slots = pl.DataFrame({"uid": uid[owners], "mk": matrix[owners, positions]}).with_row_index("slot")
    matches = union.join(slots, on=["uid", "mk"], how="inner")
    index = matches["slot"].to_numpy()
    require(len(np.unique(index)) == len(index), "duplicate canonical incumbent")
    masks = {}
    for k, name in (
        ("search", "search"),
        ("retained", "retain"),
        ("writer512", "writer512"),
        ("historical_union", None),
    ):
        support = np.zeros(matrix.shape, dtype=bool)
        support[owners[index], positions[index]] = True if name is None else matches[name].to_numpy()
        masks[k] = support
    require(
        np.array_equal(masks["historical_union"], masks["writer512"] | masks["search"])
        and not (masks["writer512"] & ~masks["retained"]).any(),
        "inconsistent incumbent membership",
    )
    offered = {}
    pos = 1
    for arm, rows in proposals.items():
        width = rows.shape[1]
        offered[arm] = {k: v[:, pos : pos + width].sum(1) for k, v in masks.items()}
        pos += width
    return {k: v[:, 0] for k, v in masks.items()}, offered


def compatibility(formula, menu):
    """Post-selection composition agreement, including unknowns as ineligible."""
    result = np.zeros((len(menu), 3), bool)
    for i, (actual, routes) in enumerate(zip(formula, menu, strict=True)):
        wanted = actual and composition(actual)
        if wanted:
            result[i] = [bool(text) and composition(text) == wanted for text in routes]
    return result


def changes(a, b):
    return dict(
        gained=int(((a > 0) & (b == 0)).sum()),
        lost=int(((a == 0) & (b > 0)).sum()),
        both=int(((a > 0) & (b > 0)).sum()),
        neither=int(((a == 0) & (b == 0)).sum()),
        higher_rr=int((a > b).sum()),
        lower_rr=int((a < b).sum()),
        positive_rr=float(np.maximum(a - b, 0).mean()),
        negative_rr=float(np.maximum(b - a, 0).mean()),
    )


def results(proposals, menus, truth, formula, family, cells, direct_rr, hit, offers, *, draws=grade.DRAWS):
    """Use all owners in each registered cell, regardless of success or eligibility."""
    rr = {k: grade.paid(matrix, truth) for k, matrix in proposals.items()}
    compat = {k: compatibility(formula, menu) for k, menu in menus.items()}
    arms = list(rr)
    reached = {k: x > 0 for k, x in rr.items()}
    reached["ceiling"] = reached["native"] | reached["free"]
    paired = [("free", "native"), ("mix", "native"), ("mix", "free")]
    references = {**hit, "direct25": direct_rr > 0}
    scores = {"direct_rr": direct_rr, **{f"{k}_rr": v for k, v in rr.items()}}
    scores.update({f"{k}_reach": v for k, v in {**references, **reached}.items()})
    for base in BASELINES:
        for name, success in reached.items():
            scores[f"{name}_over_{base}"] = success | references[base]
    scores.update({f"{k}_eligible": value.any(1) for k, value in compat.items()})
    contrasts = [(f"{a}_{metric}", f"{b}_{metric}") for metric in ("reach", "rr") for a, b in paired]
    contrasts.append(("free_eligible", "native_eligible"))
    contrasts.extend((f"{k}_over_{base}", f"{base}_reach") for k in reached for base in BASELINES)
    contrasts.extend((f"free_over_{base}", f"native_over_{base}") for base in BASELINES)
    contrasts.extend((f"{k}_rr", "direct_rr") for k in arms)
    same_menu = (menus["native"] == menus["free"]).all(1)
    both = compat["native"].any(1) & compat["free"].any(1)
    c3 = cells["c3"]
    views = dict(
        cells,
        all=np.ones(len(truth), bool),
        c3_search_miss=c3 & ~hit["search"],
        c3_retained_miss=c3 & ~hit["retained"],
        c3_union_miss=c3 & ~hit["historical_union"],
        c3_writer512_added=c3 & ~hit["search"] & hit["writer512"],
        c3_eligible_both=c3 & both,
        c3_menu_changed=c3 & ~same_menu,
        c3_menu_unchanged=c3 & same_menu,
    )
    views = {k: v for k, v in views.items() if v.any()}
    stats = grade.intervals(family, views, scores, contrasts, draws=draws)
    overlap = np.array(
        [len((set(x) & set(y)) - {""}) for x, y in zip(proposals["native"], proposals["free"], strict=True)]
    )
    summaries = {}
    for label, mask in views.items():
        details = {}
        for name, values in rr.items():
            sizes = (proposals[name][mask] != "").sum(1)
            details[name] = dict(
                keys=int(sizes.sum()),
                unsupported=int((sizes == 0).sum()),
                full=int((sizes == 16).sum()),
                key_overlap={k: int(x[mask].sum()) for k, x in offers[name].items()},
                prefix={
                    k: dict(
                        reached=int((values[mask] >= 1 / k).sum()),
                        added={
                            ref: int(((values >= 1 / k) & mask & ~references[ref]).sum()) for ref in BASELINES
                        },
                    )
                    for k in WIDTHS
                },
            )
            if name in compat:
                valid = compat[name][mask]
                details[name]["formula"] = dict(
                    first=int(valid[:, 0].sum()),
                    any=int(valid.any(1).sum()),
                    missed_eligible=int((valid.any(1) & ~reached[name][mask]).sum()),
                    hit_outside_menu=int((~valid.any(1) & reached[name][mask]).sum()),
                )
        for name, h in reached.items():
            details.setdefault(name, {}).update(
                reached=int((mask & h).sum()),
                added={k: int((mask & h & ~v).sum()) for k, v in references.items()},
                missed={k: int((mask & ~h & v).sum()) for k, v in references.items()},
            )
        details["ceiling"]["keys"] = (
            details["native"]["keys"] + details["free"]["keys"] - int(overlap[mask].sum())
        )
        summaries[label] = dict(
            n=int(mask.sum()),
            shared_keys=int(overlap[mask].sum()),
            shared_truth=int((mask & reached["native"] & reached["free"]).sum()),
            menu_changed=int((mask & ~same_menu).sum()),
            eligible_both=int((mask & both).sum()),
            free_only_eligible=int((mask & compat["free"].any(1) & ~both).sum()),
            native_only_eligible=int((mask & compat["native"].any(1) & ~both).sum()),
            controls={k: int((v & mask).sum()) for k, v in references.items()},
            arms=details,
            changes={f"{a} - {b}": changes(rr[a][mask], rr[b][mask]) for a, b in paired},
        )
    return dict(
        paired=stats, summaries=summaries, primary=stats["contrasts"]["free_reach - native_reach"]["c3"]
    )


def analyze(issued):
    uid, union, retained, direct = c3_survival.incumbent()
    proposals, routes = blind(uid, issued)
    # Every archived writer offer survived the shortlist. Excluded keys are search-only.
    channel = np.zeros(len(union), dtype=np.uint8)
    channel[union["retain"].to_numpy()] = retained["channel"].to_numpy()
    union = union.with_columns(search=pl.Series(channel != 2), writer512=pl.Series(channel != 0))
    truth, formula, family, cells = ledger(uid)
    hit, offers = lookup(uid, union, truth, proposals)
    direct_rr = grade.paid(direct, truth)
    c3 = cells["c3"]
    require(
        not ((direct_rr > 0) & ~hit["retained"]).any()
        and ((direct_rr > 0).sum(), hit["retained"].sum(), hit["historical_union"].sum()) == (784, 792, 816)
        and [int(hit[k][c3].sum()) for k in ("search", "writer512", "retained", "historical_union")]
        == [193, 204, 221, 225],
        "historical reach or owner alignment changed",
    )
    return results(proposals, routes, truth, formula, family, cells, direct_rr, hit, offers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, help="SHA-256 of the frozen paired resolution.json")
    args = parser.parse_args()
    require(re.fullmatch("[a-f0-9]{64}", args.sha), "invalid resolution digest")
    target = OUTPUT / f"grade_{args.sha}.json"
    require(not target.exists(), "already graded")
    with Scope() as scope:
        from scripts.discovery import free_resolve

        report = analyze(free_resolve.load(args.sha))
    report.update(
        schema="casmi.discovery.free-grade.v1",
        allow_promotion=False,
        resolution=args.sha,
        sources={
            "judge": grade.sha(Path(__file__).read_bytes()),
            "resolve": grade.sha(Path(free_resolve.__file__).read_bytes()),
            "incumbent": grade.sha(Path(c3_survival.__file__).read_bytes()),
            "intervals": grade.sha(Path(grade.__file__).read_bytes()),
            "ledger": history.SHA,
            "policy": archive.POLICY,
            "union": archive.UNION,
            "retained": grade.SLOTS,
            "prior": grade.PRIOR,
            "formulas": PINS[W1],
        },
        usage=process(),
        scope=scope.report(),
    )
    with target.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(target, grade.sha(target.read_bytes()), report["usage"], report["primary"])
    for label in ("c3", "NP97", "e180", "v13_C1C2"):
        group = report["summaries"][label]
        print(label, group["changes"]["free - native"])
        for arm, row in group["arms"].items():
            print(arm, row["reached"], row["added"], report["paired"]["scores"][label].get(arm + "_rr"))


if __name__ == "__main__":
    main()
