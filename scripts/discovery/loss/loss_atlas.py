"""Account for every development point lost at retrieval, pruning or ranking.

No fitted models, sampling of rival sets or post-hoc changes to the denominator.
Rival deletions explain errors with the answer known. They are not predictions.
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import ANCHOR_SHA, PINS
from casmi.eval.transfer import checked
from casmi.metric import expected_rr, place
from casmi.usage import process
from scripts.discovery import choice, choice_inputs
from scripts.discovery import choice_attribution as attr
from scripts.posterior.domains import _design

DATA = Path("data")
ROOT = DATA / "tmp/reach_vs_order_20261211"
TARGET = DATA / "tmp/loss_atlas_20261211"
RIVALS = ("same_formula_within", "same_formula_cross", "different_formula_within", "different_formula_cross")
STAGES = ("missing", "filtered", "shortlist", *RIVALS)


def allocate(counts):
    """Share exact RR loss over all orders of adding the four groups of incorrect keys."""
    k = counts.shape[2]
    require(counts.shape[0] == 2 and k == 4 and np.min(counts) >= 0, "invalid rival counts")
    include = (np.arange(2**k)[:, None] >> np.arange(k)) & 1
    table = expected_rr(*(counts @ include.T))
    result = np.zeros((counts.shape[1], k))
    for j in range(k):
        for mask in np.flatnonzero(include[:, j] == 0):
            weight = 1 / (k * comb(k - 1, int(mask).bit_count()))
            result[:, j] += (table[:, mask] - table[:, mask | (1 << j)]) * weight
    np.testing.assert_allclose(result.sum(axis=1), 1 - table[:, -1], atol=1e-12)
    require((result >= -1e-12).all(), "negative rival loss")
    return table[:, -1], result, table


def account(start, truth, generated, formulas, scores, proposed, available):
    """All candidate columns are per distinct canonical key, ordered by question."""
    n = len(start)
    owner = np.repeat(np.arange(n), np.diff(np.r_[start, len(truth)]))
    ntruth = np.add.reduceat(truth.astype(int), start)
    present = ntruth == 1
    require(np.isfinite(scores).all() and (ntruth <= 1).all(), "duplicate truth or unscored key")
    require(np.all(~present | available) and np.all(~available | proposed), "support is not nested")
    ix = np.maximum.reduceat(np.where(truth, np.arange(len(truth)), 0), start)
    above, tied = place(scores, scores[ix[owner]])
    valid = present[owner] & ~truth
    # For absent truths, all penalties belong to reach, never the winning decoy.
    other = (formulas != formulas[ix[owner]]).astype(int) * 2 + (generated != generated[ix[owner]])
    counts = np.zeros((2, n, len(RIVALS)), int)
    for row, mask in zip(counts, (above, tied), strict=True):
        use = valid & mask
        np.add.at(row, (owner[use], other[use]), 1)
    rr, effects, table = allocate(counts)
    rr *= present
    pieces = np.column_stack((~proposed, proposed & ~available, available & ~present, effects))
    np.testing.assert_allclose(rr + pieces.sum(axis=1), 1, atol=1e-12)
    best = counts[0].sum(axis=1)
    ties = counts[1].sum(axis=1)
    return dict(
        rr=rr,
        pieces=pieces,
        support=present,
        generated=generated[ix] & present,
        top1=(best == 0) * present / (ties + 1),
        top25=np.clip((25 - best) / (ties + 1), 0, 1) * present,
        within_only=table[:, 5] * present,
        same_formula_only=table[:, 3] * present,
        same_within_only=table[:, 1] * present,
    )


def load(*, capture=None):
    panel, masks = roster(DATA)
    frame, qids = _design(DATA, panel, masks)
    keep = masks["v13_C1C2"] | masks["c3"]
    all_rows = pl.read_parquet(checked(ROOT / "per_query.parquet", ANCHOR_SHA)).sort("uid")
    require(
        all_rows["uid"].equals(panel["uid"]) and all_rows["truth_key"].equals(panel["truth_key"]),
        "bad archive",
    )
    population = all_rows.filter(pl.Series(keep))
    ids = population["uid"]
    truth = population["truth_key"].to_numpy()
    cells = {k: v[keep] for k, v in masks.items()}
    # Keep the historical C3-only views out of the exact denominator.
    extra = all_rows.filter(pl.Series(~keep))
    require(extra.height == 167 and len(ids) == 845, "wrong exact or extra cohort")
    a = pl.read_parquet(
        checked(ROOT / "v32_rows.parquet", PINS["issued_keys"]),
        columns=["uid", "mk", "is_c3", "score", "formula", "is_alt_precursor_hyp", "metric_key"],
    )
    a = (
        a.filter(pl.col("uid").is_in(ids.implode()) & (pl.col("is_alt_precursor_hyp") == 0))
        .sort(["uid", "mk", "score", "metric_key"], descending=[False, False, True, False])
        .unique(["uid", "mk"], maintain_order=True)
    )
    require(a["uid"].unique(maintain_order=True).equals(ids), "missing search question")
    sizes = a.group_by("uid", maintain_order=True).len()["len"].to_numpy().astype(int)
    start = sizes.cumsum() - sizes

    def col(k):
        return population[k].to_numpy()

    s = col("v32_post")
    v32 = account(
        start,
        a["mk"].to_numpy() == np.repeat(truth, sizes),
        a["is_c3"].to_numpy().astype(bool),
        a["formula"].to_numpy(),
        a["score"].to_numpy(),
        col("v32_pre"),
        s,
    )
    require(np.array_equal(v32["support"], s), "search presence mismatch")
    np.testing.assert_allclose(v32["rr"], col("v32_rr"), atol=1e-12)

    first, d, keys, rows, _ = choice_inputs.inputs()
    require(ids.equals(first), "choice owner mismatch")
    receipt = json.loads(checked(choice.base.ROOT / "choice.json", attr.PRIMARY).read_bytes())
    for src, entry in zip(
        (choice.choice_model, choice.choice_inputs, choice.choice_observations),
        receipt["sources"],
        strict=True,
    ):
        checked(Path(src.__file__), entry["sha256"])
    with np.load(checked(choice.choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as f:
        features = dict(f)
    require(
        features["slots"].item() == choice.choice_observations.slot_hash(rows["uid"], keys[d.retain]),
        "offer order",
    )
    menu = choice.choice_model.menus(d, rows.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy(), features)
    bound = rows.select("uid", "mk", "writer_formula").join(
        a.select("uid", "mk", "formula", "is_c3"),
        on=["uid", "mk"],
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    formula = bound.select(pl.coalesce("formula", "writer_formula")).to_series()
    require(not formula.null_count() and not a["formula"].null_count(), "missing formulas")
    generated = bound["is_c3"].fill_null(1).to_numpy().astype(bool)
    target = keys == truth[d.owner]
    writer = np.logical_or.reduceat(target & np.isfinite(d.writer), d.start)
    union = np.logical_or.reduceat(target, d.start)
    require(np.array_equal(union, s | writer), "union support mismatch")
    meta = json.loads(
        checked(
            DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json", PINS["panel_meta"]
        ).read_bytes()
    )
    folds = np.array([meta["uid_to_fold"][q] for q in ids])
    methods = {"v32": v32}
    for key, axis, prefix in (
        ("panel", folds, ""),
        ("libraries", frame[qids]["library"].to_numpy(), "transfer_"),
    ):
        for arm in ("global", "direct"):
            score = attr.reconstruct(menu, axis, receipt["full"]["fits"][key], arm)
            if capture is not None and arm == "direct":
                capture[prefix + arm] = menu.start, target[d.retain], generated, score
            methods[prefix + arm] = account(
                menu.start,
                target[d.retain],
                generated,
                formula.to_numpy(),
                score,
                col("v32_pre") | writer,
                union,
            )
    grades = {k: v["rr"] for k, v in methods.items()}
    grades.update(
        v13_raw_window=col("rr_ship_raw"), v13_oracle=col("rr_ship_oracle"), v13_no_writer=col("rr_nw_raw")
    )
    for arm, y in grades.items():
        if arm != "v13_no_writer":
            mix = 0.85 * y[cells["v13_C1C2"]].mean() + 0.15 * y[cells["c3"]].mean()
            require(abs(mix - receipt["full"]["scores"]["exact"][arm]) < 1e-10, f"{arm} grade changed")
    for name, label in (
        ("pool", population["pool"]),
        ("library", frame[qids]["library"]),
        ("instrument", frame[qids]["instrument"]),
        ("polarity", frame[qids]["polarity"]),
        ("scans", frame[qids]["multiplicity"]),
    ):
        for k in sorted(label.unique()):
            cells[f"{name}/{k}"] = label.to_numpy() == k
    for name, mask in (
        ("mass_lt300", col("mass") < 300),
        ("mass_300_550", (col("mass") >= 300) & (col("mass") < 550)),
        ("mass_ge550", col("mass") >= 550),
        ("abs_ppm_gt10", abs(col("raw_ppm")) > 10),
        ("writer_add", writer & ~s),
        ("shared_with_writer", writer & s),
    ):
        cells[name] = mask
    for name in ("np250", "np_lowlit", "np_highlit", "pub", "e180", "heavy550_notwin"):
        for c in ("v13_C1C2", "c3"):
            cells[name + "/" + c] = cells[name] & cells[c]
    for name, mask in list(cells.items()):
        if (
            name.startswith(("pool/", "library/", "instrument/", "mass_", "polarity/", "scans/"))
            or name == "abs_ppm_gt10"
        ):
            for c in ("v13_C1C2", "c3"):
                cells[name + "/" + c] = mask & cells[c]
    cells["within_10ppm"] = abs(col("raw_ppm")) <= 10
    cells["within_10ppm_members"] = cells["within_10ppm"] & cells["v13_C1C2"]
    for name in ("analogue", "unseen"):
        cells["masked_writer/" + name] = (col("writer_exposure") == name) & cells["c3"]
    cells["no_strict_copy_flag"] = ~choice.audit.exclusion(ids, frame[qids]["family"].to_numpy())
    return population, cells, frame[qids]["family"].to_numpy(), methods, grades, extra, union, writer


def view(mask, weight, methods, grades, v13_present, union, writer):
    def avg(v):
        return float(weight @ v)

    result = dict(
        n=int(mask.sum()),
        scores={k: avg(x) for k, x in grades.items()},
        writer=int((writer & mask).sum()),
        union=int((union & mask).sum()),
    )
    for arm in ("v32", "global", "direct", "transfer_direct"):
        a = methods[arm]
        y = a["rr"]
        debit = weight @ a["pieces"]
        base = dict(
            parts=dict(zip(STAGES, debit.tolist(), strict=True)),
            retained=int((a["support"] & mask).sum()),
            generated_truth=int((a["generated"] & mask).sum()),
            top1=avg(a["top1"]),
            top25=avg(a["top25"]),
            tail_cost=avg(1 - a["top25"]),
            inside_cost=avg(a["top25"] - y),
            if_filter_formula=avg(a["same_formula_only"] - y),
            if_filter_channel=avg(a["within_only"] - y),
            if_filter_both=avg(a["same_within_only"] - y),
        )
        for ref, support in v13_present.items():
            other = grades[ref]
            d = other - y
            loss = np.maximum(d, 0)
            shared = support & a["support"]
            base[ref] = dict(
                behind=int(((d > 1e-10) & mask).sum()),
                ahead=int(((d < -1e-10) & mask).sum()),
                gross=avg(loss),
                credit=avg(np.maximum(-d, 0)),
                shared_unresolved=avg(1 - np.maximum(other, y)),
                net=avg(d),
                missing=avg(loss * ~a["support"]),
                common=avg(loss * shared),
                missing_count=int((mask & (d > 1e-10) & ~a["support"]).sum()),
                common_count=int((mask & (d > 1e-10) & shared).sum()),
                rank1_only=int((mask & (other == 1) & (y < 1 - 1e-10)).sum()),
                lost_rank1=int((mask & (y == 1) & (other < 1 - 1e-10)).sum()),
            )
            require(
                abs(avg(loss) - avg(loss * shared) - avg(loss * ~a["support"])) < 1e-10, "uncredited support"
            )
        result[arm] = base
    return result


def run():
    pop, cells, groups, methods, grades, extra, union, writer = load()
    member = cells["v13_C1C2"]
    miss = cells["c3"]
    weight = 0.85 * member / member.sum() + 0.15 * miss / miss.sum()
    refs = {
        "v13_raw_window": pop["post_ship_raw"].to_numpy(),
        "v13_oracle": pop["post_ship_oracle"].to_numpy(),
    }
    views = {
        k: view(m, m / m.sum(), methods, grades, refs, union, writer) for k, m in cells.items() if m.any()
    }
    views["exact"] = view(cells["all"], weight, methods, grades, refs, union, writer)
    ci_cells = {k: v for k, v in cells.items() if len(np.unique(groups[v])) >= 20}
    tests = [(a, b) for a in ("v32", "direct", "transfer_direct", "global") for b in refs]
    tests += [("direct", "v32"), ("direct", "global"), ("v13_oracle", "v13_raw_window")]
    uncertainty = paired(groups, ci_cells, grades, tests, draws=8192)
    # The historical v13cond population includes extra views not available to the writer.
    for block in [uncertainty["scores"], *uncertainty["contrasts"].values()]:
        block.pop("v13cond")
    exact_13 = grades["v13_raw_window"]
    union3 = np.maximum.reduce([grades["v32"], grades["direct"], exact_13])
    rest = {
        c: float(extra[c].mean()) for c in ("v32_rr", "rr_ship_oracle", "rr_ship_raw", "v32_post", "v32_iss")
    }
    result = dict(
        views=views,
        paired=uncertainty,
        extra_167=rest,
        three_way_perfect_choice=float(weight @ union3),
        inputs=dict(choice=attr.PRIMARY, archive=ANCHOR_SHA, ranked=PINS["issued_keys"]),
        usage=process(),
        scope="Adaptive development accounting, no holdout or silver labels.",
        allow_promotion=False,
    )
    TARGET.mkdir(exist_ok=True)
    with (TARGET / "report_slices.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(views["exact"], rest, result["usage"])


if __name__ == "__main__":
    run()
