"""Account for irreversible answer losses in the archived 238 masked development cases.

This module reads published support and rankings. It never generates or scores a candidate.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import metric, receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import system_grade, system_reach
from scripts.v34 import slate_prior

TMP = Path("data/tmp")
OUT = TMP / "discovery_c3_survival_20261211/receipt.json"
UPSTREAM = "693e4da18e465bce7664304c23163bea8af5ccdbecc26f91ec33b1f9aba20447"
SEARCH = "d0e66bc4848222c3cf2f223e33f5c4597ed65a9316f49940b39351830d3ec8ee"
W1 = "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f"
WRITER = "bc7e722b36bea61ad8dd2b40dcf9bfd04816b0324f89cfc1764ecb4f08fb0998"
ORIGINAL = "cbdf8262384a138aa537ef9329d168b29b4b36fa5a40dfdfce39de5e8d32ada1"
ATLAS = "fc160f5acf377ef7a786efe5b82c829fab4791a8ddf6aceeffa6c9ef1e6e6cb9"
KEY = ["uid", "mk"]
BUDGETS = (1, 4, 8, 16)


def incumbent():
    """Bind the original Direct logits and issued order by owner and canonical key, without labels."""
    policy = system_reach.POLICY
    meta, uid, ranking = system_grade.read_release(policy)
    grade = json.loads(checked(system_grade.OUTPUT / f"grade_{policy}.json", system_reach.GRADE).read_bytes())
    require(grade["receipt"] == policy and grade["policy"] == meta["predictions"], "wrong Direct menu")
    union = pl.read_parquet(
        checked(TMP / "wide_rank_20261211/full_held.parquet", system_reach.UNION),
        columns=["uid", "mk", "retain"],
    )
    retained = union.filter("retain")
    require(
        union.height == 429665
        and retained.height == 34615
        and system_reach.slot_digest(union) == system_reach.KEYS
        and system_reach.slot_digest(retained) == grade["roster"]["slots"] == system_grade.SLOTS
        and union["uid"].unique(maintain_order=True).to_list() == uid.tolist(),
        "different Direct keys",
    )
    d = slate_prior.load(system_grade.PRIOR)
    issued = ranking["direct"]
    require(
        np.array_equal(uid[d["owner"]], retained["uid"].to_numpy())
        and np.array_equal(system_grade.order(d["start"], retained["mk"].to_numpy(), d["direct"]), issued),
        "Direct slot order mismatch",
    )
    retained = retained.with_columns(
        *(pl.Series(k, d[k]) for k in ("direct", "channel", "formula_id", "generated"))
    )
    return uid, union, retained, issued


def writer_inputs(uid):
    """Use the original V5 receipt checks and absolute opaque order, including non-masked owners."""
    from scripts.discovery import writer_uniform
    from scripts.v33.masked_policy import opaque

    axis = pl.DataFrame({"uid": uid, "id": [opaque(u) for u in uid]}).sort("id").with_row_index("route_q")
    published, _, routes = writer_uniform.bind(WRITER, axis)
    require(axis["id"].n_unique() == len(uid), "opaque collision")
    offers = (
        published.rename({"molecule_id": "id", "metric_key": "mk", "rank": "writer_rank"})
        .join(axis.select("id", "uid"), on="id", validate="m:1")
        .select("uid", "mk", "writer_rank", "formula")
    )
    require(offers.height == len(published), "unmatched writer row")
    return axis, offers, routes


def targets(axis):
    fields = [
        "uid",
        "mol_id",
        "truth_key",
        "formula",
        "pool",
        "declared_formula",
        "final_formula",
        "final_db_formula",
        "v32_pre",
        "v32_post",
        "base_primary",
        "p1_hit",
        "guided_blocked",
        "p2_full",
        "iso_full",
        "v32_rr",
        "post_ship_raw",
        "rr_ship_raw",
    ]
    panel = (
        pl.scan_parquet(checked(TMP / "discovery_upstream_loss_20261211/owners.parquet", UPSTREAM))
        .filter(pl.col("masked_c3") & pl.col("uid").is_in(axis["uid"].implode()))
        .select(fields)
        .collect()
        .join(axis.select("uid", "route_q"), on="uid", validate="1:1")
        .sort("uid")
    )
    w1 = pl.read_parquet(
        checked(Path("data/splits/queries.parquet"), W1), columns=["mol_id", "key", "formula"]
    )
    index = panel.select(
        pl.col("uid").str.extract(r"^w1:(\d+)(?::c3)?$", 1).cast(pl.Int64).alias("mol_id")
    ).join(w1, on="mol_id", validate="1:1", maintain_order="left")
    require(
        panel.height == panel["truth_key"].n_unique() == 238
        and (panel["pool"] == "np").sum() == 97
        and (panel["pool"] == "e180").sum() == 141
        and panel.select("mol_id", "truth_key", "formula").equals(index.rename({"key": "truth_key"}))
        and not any(panel.null_count().row(0)),
        "wrong masked owners, W1 targets or formulas",
    )
    return panel


def formula_coverage(panel, offers, routes):
    """First supporting route and K16 formula counts use 36083's original as-drawn comparison."""
    from scripts.discovery.resolve_blind import composition

    wanted = dict(zip(panel["uid"], map(composition, panel["formula"]), strict=True))
    prompts = {i: [] for i in panel["route_q"]}
    for qid, route, formula in routes.select("qid", "route", "formula").iter_rows():
        if qid in prompts:
            prompts[qid].append((route, composition(formula)))
    first = []
    for uid, qid in panel.select("uid", "route_q").iter_rows():
        menu = prompts[qid]
        require(
            wanted[uid] and [r for r, _ in menu] == [0, 1, 2],
            "incomplete or reordered masked prompts",
        )
        first.append(next((r + 1 for r, f in menu if f == wanted[uid]), 0))
    counts = dict.fromkeys(wanted, 0)
    for uid, formula in offers.select("uid", "formula").iter_rows():
        if uid in counts:
            counts[uid] += int(composition(formula) == wanted[uid])
    return np.array(first), np.array([counts[u] for u in panel["uid"]])


def combine(search, writer):
    """Reconstruct primary search, canonical union, and the all-writer plus search-exclusive top 25."""
    search = search.group_by(KEY).agg(pl.col("score").max())
    require(search["score"].is_finite().all(), "unscored search")
    return (
        search.join(writer.select(*KEY, "writer_rank"), on=KEY, how="full", coalesce=True, validate="1:1")
        .with_columns(
            exclusive=pl.when(pl.col("writer_rank").is_null())
            .then(pl.col("score"))
            .rank("min", descending=True)
            .over("uid")
        )
        .with_columns(retain=pl.col("writer_rank").is_not_null() | (pl.col("exclusive") <= metric.MAX_RANK))
    )


def proposals(panel, offers, union):
    uids = panel["uid"].implode()
    raw = (
        pl.scan_parquet(checked(TMP / "reach_vs_order_20261211/v32_rows.parquet", SEARCH))
        .filter(pl.col("uid").is_in(uids))
        .select("uid", "mk", "score", "is_alt_precursor_hyp", "formula")
        .collect()
    )
    primary = raw.filter(pl.col("is_alt_precursor_hyp") == 0)
    proposed = combine(primary, offers.filter(pl.col("uid").is_in(uids)))
    check = union.filter(pl.col("uid").is_in(uids))
    require(
        proposed.height == check.height and proposed.join(check, on=[*KEY, "retain"], how="anti").is_empty(),
        "different masked proposal support",
    )
    key = panel.select("uid", pl.col("truth_key").alias("mk"))
    truth = key.join(proposed, on=KEY, how="left", validate="1:1", maintain_order="left")
    before = key.join(raw, on=KEY, how="semi")
    require(
        key["uid"].is_in(before["uid"].implode()).equals(panel["v32_pre"])
        and truth["score"].is_not_null().equals(panel["v32_post"]),
        "pre/post search support differs",
    )
    # The upstream audit compared formula strings with charge suffixes removed on both sides.
    actual = primary.join(panel.select("uid", pl.col("formula").alias("wanted")), on="uid")

    def same(name):
        return pl.col(name).str.replace(r"[+-]\d*$", "")

    matching = (
        actual.filter(same("formula") == same("wanted"))
        .group_by("uid")
        .agg(pl.col("mk").n_unique().alias("formula_keys"))
    )
    n = key.join(matching, on="uid", how="left", maintain_order="left")["formula_keys"].fill_null(0)
    require((n > 0).equals(panel["final_formula"]), "search formula drift")
    counts = proposed.group_by("uid").agg(
        search=pl.col("score").count(),
        novel=pl.col("score").null_count(),
        shared=(pl.col("score").is_not_null() & pl.col("writer_rank").is_not_null()).sum(),
        kept=pl.col("retain").sum(),
    )
    counts = key.join(counts, on="uid", how="left", validate="1:1", maintain_order="left")
    return dict(
        writer_rank=truth["writer_rank"].fill_null(0).to_numpy(),
        retain=truth["retain"].fill_null(False).to_numpy(),
        v32_formula_keys=n.to_numpy(),
        **{k: counts[k].to_numpy() for k in ("search", "novel", "shared", "kept")},
    )


def ranks(start, scores, truth):
    """Truth-relative ties on complete retained lists. A missing truth never receives a rank."""
    sizes = np.diff(np.r_[start, len(truth)])
    require(
        start[0] == 0 and (sizes > 0).all() and len(scores) == len(truth) and np.isfinite(scores).all(),
        "invalid Direct segments",
    )
    n = np.add.reduceat(truth.astype(int), start)
    require((n <= 1).all(), "duplicate truth key")
    hit = n == 1
    owner = np.repeat(np.arange(len(start)), sizes)
    target = np.zeros(len(start))
    target[hit] = scores[truth]
    above, level = metric.place(scores, target[owner])
    better = np.add.reduceat(above.astype(int), start) * hit
    ties = np.add.reduceat(level.astype(int), start) * hit
    rank = np.add.reduceat(
        ((scores > target[owner]) | ((scores == target[owner]) & ~truth)).astype(int), start
    )
    width = np.maximum(1, ties)
    return dict(
        hit=hit,
        better=better,
        width=ties,
        exact_bound=(rank + 1) * hit,
        rr=metric.expected_rr(better, width - 1) * hit,
        one=(hit & (better == 0)) / width,
        paid=hit * np.clip((metric.MAX_RANK - better) / width, 0, 1),
    )


def direct(panel, uid, retained, issued):
    selected = retained.filter(pl.col("uid").is_in(panel["uid"].implode()))
    positions = np.searchsorted(uid, panel["uid"].to_numpy())
    groups = selected.group_by("uid", maintain_order=True).len()
    require(groups["uid"].equals(panel["uid"]), "wrong masked Direct segments")
    n = groups["len"].to_numpy().astype(int)
    start = n.cumsum() - n
    answers = panel["truth_key"].to_numpy()
    truth = np.repeat(answers, n) == selected["mk"].to_numpy()
    output = ranks(start, selected["direct"].to_numpy(), truth)
    issued_here = issued[positions]
    found = issued_here == answers[:, None]
    # The issued order is score descending then key ascending. Also compute positions below rank 25.
    ordered = selected.sort(["uid", "direct", "mk"], descending=[False, True, False])
    yes = ordered["mk"].to_numpy() == np.repeat(answers, n)
    actual = np.zeros(len(answers), int)
    hit = output["hit"]
    actual[hit] = np.flatnonzero(yes) - start[hit] + 1
    require(
        np.array_equal(np.where(actual <= metric.MAX_RANK, actual, 0), found.any(1) * (1 + found.argmax(1)))
        and np.all(actual <= output.pop("exact_bound")),
        "issued ranks drifted",
    )
    lead = ordered[start]
    nonfirst = actual > 1
    win = np.zeros(len(n), bool)
    win[hit] = lead["formula_id"].to_numpy()[hit] == selected["formula_id"].to_numpy()[truth]
    return dict(
        **output,
        actual=actual,
        same_formula_loss=win & nonfirst,
        db_loss=nonfirst & ~lead["generated"].to_numpy(),
        generated_answer=hit & np.logical_or.reduceat(truth & selected["generated"].to_numpy(), start),
    )


def first_loss(pre, search, writer, kept, rank):
    """Cross-stream assignment. The three support sets are nested after taking the union."""
    all_keys = pre | writer
    available = search | writer
    require(
        np.all(~search | pre)
        and np.all(~writer | kept)
        and np.all(~kept | available)
        and np.array_equal(kept, rank > 0),
        "inconsistent stage support",
    )
    return dict(
        never_proposed=~all_keys,
        removed_alternate=all_keys & ~available,
        shortlist=available & ~kept,
        below_25=rank > metric.MAX_RANK,
        rank_2_to_25=(rank > 1) & (rank <= metric.MAX_RANK),
        rank_1=rank == 1,
    )


def census(d):
    kept = d["retain"]
    search = d["v32_post"]
    writer = d["writer_rank"] > 0
    menu = d["formula_route"] > 0
    pre = d["v32_pre"]
    proposed = search | writer
    rr, rank = d["rr"], d["actual"]
    n = len(kept)
    require(np.array_equal(kept, d["hit"]), "different retained support")
    first = first_loss(pre, search, writer, kept, rank)
    require(np.all(np.sum(list(first.values()), axis=0) == 1), "loss partition")
    origin = dict(
        v32_only=search & ~writer, both=search & writer, v5_only=~search & writer, neither=~proposed
    )
    v13 = d["rr_ship_raw"]
    ordered = np.where((rank > 0) & (rank <= metric.MAX_RANK), 1 / np.maximum(1, rank), 0)

    def count(x):
        return int(x.sum())

    def profile(mask):
        return dict(
            n=count(mask),
            menu=count(mask & menu),
            retained=count(mask & kept),
            issued_25=count(mask & (ordered > 0)),
            issued_1=count(mask & (rank == 1)),
            expected_25=float(d["paid"][mask].sum()),
            expected_1=float(d["one"][mask].sum()),
            rr_sum=float(rr[mask].sum()),
            v13_rr_sum=float(v13[mask].sum()),
            v13_support=count(mask & d["post_ship_raw"]),
            v13_25=count(mask & (v13 > 0)),
            v13_ahead=count(mask & (v13 > rr + 1e-10)),
            direct_ahead=count(mask & (rr > v13 + 1e-10)),
            gross_v13=float(np.maximum(v13[mask] - rr[mask], 0).sum()),
            gross_direct=float(np.maximum(rr[mask] - v13[mask], 0).sum()),
            same_formula_lost=count(mask & d["same_formula_loss"]),
            db_won=count(mask & d["db_loss"]),
            same_formula_db_won=count(mask & d["db_loss"] & d["same_formula_loss"]),
        )

    def bottlenecks(mask):
        return dict(
            n=count(mask),
            **{
                k: count(d[k] & mask)
                for k in (
                    "declared_formula",
                    "final_formula",
                    "final_db_formula",
                    "base_primary",
                    "p1_hit",
                    "guided_blocked",
                    "p2_full",
                    "iso_full",
                )
            },
            with_prompt=count(mask & menu),
            with_same_formula_offer=count(mask & (d["writer_formula_keys"] > 0)),
            search_formula_keys=count(d["v32_formula_keys"][mask]),
            writer_formula_keys=count(d["writer_formula_keys"][mask]),
        )

    limits = dict(
        v32_pre=count(pre),
        v32_primary=count(search),
        v5_k16=count(writer),
        pre_union=count(pre | writer),
        primary_union=count(proposed),
        retained=count(kept),
        issued_25=count(ordered > 0),
        issued_1=count(rank == 1),
    )
    masses = dict(
        never_proposed=count(~(pre | writer)),
        removed_alternate=count((pre | writer) & ~proposed),
        shortlist=count(proposed & ~kept),
        order_to_25=float(count(kept) - d["paid"].sum()),
        order_inside_25=float((d["paid"] - rr).sum()),
        actual_rr=float(rr.sum()),
    )
    require(abs(sum(masses.values()) - n) < 1e-10, "unbalanced loss accounting")
    return dict(
        n=n,
        support=limits,
        oracle_mrr={k: v / n for k, v in limits.items()},
        first_loss={k: profile(v) for k, v in first.items()},
        rr_mass=masses,
        origins={k: profile(v) for k, v in origin.items()},
        candidates={k: count(d[k]) for k in ("search", "novel", "shared", "kept")},
        joint=[
            dict(
                v32=bool(s),
                menu=bool(m),
                writer=bool(w),
                n=count((search == s) & (menu == m) & (writer == w)),
            )
            for s in (0, 1)
            for m in (0, 1)
            for w in (0, 1)
        ],
        prompt=dict(
            first=count(d["formula_route"] == 1),
            any=count(menu),
            menu_or_v32=count(search | menu),
            offered=count(d["writer_formula_keys"] > 0),
            off_menu_key=count(writer & ~menu),
        ),
        by_k={
            str(k): dict(
                writer=count(writer & (d["writer_rank"] <= k)),
                additions=count(~search & writer & (d["writer_rank"] <= k)),
                union=count(search | (writer & (d["writer_rank"] <= k))),
            )
            for k in BUDGETS
        },
        bottlenecks={
            k: bottlenecks(m)
            for k, m in dict(
                all=np.ones(n, bool),
                v32_miss=~search,
                v5_rescue=origin["v5_only"],
                v5_miss=~writer,
                both_miss=origin["neither"],
            ).items()
        },
        ties=dict(
            answers=count(d["width"] > 1),
            head=count((d["one"] > 0) & (d["one"] < 1)),
            cutoff=count((d["paid"] > 0) & (d["paid"] < 1)),
        ),
        expected_25=float(d["paid"].sum()),
        expected_1=float(d["one"].sum()),
        issued_mrr=float(ordered.mean()),
        expected_mrr=float(rr.mean()),
        v13_raw_mrr=float(v13.mean()),
        total=profile(np.ones(n, bool)),
        order_histogram=np.bincount(rank)[1:].tolist(),
    )


def verify(report, original, atlas):
    """Fail on disagreements with both historical grade receipts, even if total counts compensate."""
    p = report["prompt"]
    s = report["support"]
    v = atlas["direct"]
    require(
        report["n"] == original["n"] == atlas["n"]
        and s["v32_primary"] == original["incumbent"]
        and s["v5_k16"] == atlas["writer"]
        and s["primary_union"] == original["union"] == atlas["union"]
        and s["retained"] == v["retained"]
        and p["first"] == original["formula_first"]
        and p["any"] == original["formula_reach"]
        and report["candidates"]["novel"] == original["distinct_new"],
        "previous support totals disagree",
    )
    for k, cell in report["by_k"].items():
        require(
            cell["writer"] == original["writer_by_k"][k] and cell["additions"] == original["gains_by_k"][k],
            "changed native prefix",
        )
    np.testing.assert_allclose(
        [
            report["expected_mrr"],
            report["v13_raw_mrr"],
            report["expected_25"] / report["n"],
            report["expected_1"] / report["n"],
        ],
        [atlas["scores"]["direct"], atlas["scores"]["v13_raw_window"], v["top25"], v["top1"]],
        rtol=0,
        atol=1e-11,
    )


def run():
    uid, union, retained, issued = incumbent()
    axis, offers, routes = writer_inputs(uid)
    original = json.loads(checked(TMP / "discovery_20261211/raw-v5-grade.json", ORIGINAL).read_bytes())
    atlas = json.loads(checked(TMP / "loss_atlas_20261211/report_slices.json", ATLAS).read_bytes())
    require(original["release"] == WRITER, "changed graded V5")
    panel = targets(axis)
    first, formula_keys = formula_coverage(panel, offers, routes)
    data = dict(
        **{k: panel[k].to_numpy() for k in panel.columns if panel[k].dtype in (pl.Boolean, pl.Float64)},
        **proposals(panel, offers, union),
        **direct(panel, uid, retained, issued),
        formula_route=first,
        writer_formula_keys=formula_keys,
    )
    result = {}
    for name, prior, section in (
        ("c3", "c3", "c3"),
        ("np", "c3_other", "pool/np/c3"),
        ("e180", "c3_e180", "pool/e180/c3"),
    ):
        selected = np.ones(len(panel), bool) if name == "c3" else (panel["pool"] == name).to_numpy()
        part = census({k: a[selected] for k, a in data.items()})
        verify(part, original["result"][prior], atlas["views"][section])
        result[name] = part
    return result


def main():
    with usage.Scope() as scope:
        result = run()
    sources = dict(
        policy=system_reach.POLICY,
        grade=system_reach.GRADE,
        union=system_reach.UNION,
        direct=system_grade.PRIOR,
        slots=system_grade.SLOTS,
        upstream=UPSTREAM,
        primary=SEARCH,
        w1=W1,
        writer=WRITER,
        writer_grade=ORIGINAL,
        loss_atlas=ATLAS,
    )
    doc = dict(
        schema="casmi.discovery.c3-survival.v1",
        allow_promotion=False,
        population="exposed W1 masked only",
        source=sources,
        tie_rtol=metric.TIE_RTOL,
        cutoff=metric.MAX_RANK,
        report=result,
        script=receipt.file_digest(Path(__file__)),
        usage=dict(process=usage.process(), scope=scope.report()),
    )
    json.dumps(doc, allow_nan=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    require(not OUT.exists(), "refuse to replace an existing survival ledger")
    receipt.write(OUT, doc)
    print(json.dumps(dict(digest=receipt.file_digest(OUT), usage=doc["usage"])))
    print(json.dumps({k: v["support"] for k, v in result.items()}))


if __name__ == "__main__":
    main()
