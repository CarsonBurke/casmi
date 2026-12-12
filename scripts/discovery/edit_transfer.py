"""Guided edit ranking on the archived 845 development roster.

Every order is fixed from candidate scores and proposal provenance alone.
Only the external reader can see a target, family or panel cell.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from casmi.absent import slotfill
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from casmi.fusion import z
from casmi.metric import grouped_rr
from casmi.usage import process
from scripts.discovery.edit_transfer_held import interventions, writer_fusion
from scripts.discovery.incumbent_terms import CONTROL, WEIGHTS
from scripts.discovery.incumbent_transfer import BUNDLE, ISSUED, LANES, ROOT, SLATES, SLOTS
from scripts.posterior.prepare import CANON, INPUTS, PANEL, SCORE, SPLIT, TEST

BASE = Path("data/tmp")
COMP = BASE / "kaggle_v8_composition_20261128" / "w1-comparator-v2"
STAGES = (
    "800ad6a0335a0fe478ebf073d9fa6d6968067686dec652e8487cc1155441dad5",
    "e71ad640497f86fa09270918b375907f5295304dd7f50be7d31aadf9e6062a7b",
    "0371be8ececdd98290b753ec36b47859c149741c246108bfa34d63ad0bd2384d",
    "eccd56146b36a531e98db1915acd78958b24775e0a83fbd2f29f44fc0bbd5ee7",
    "c8cd6026b660e0c7cfd8203aa7e74f5237beb71e4d875b394a858b7db4ad6e1a",
    "3a60f11d6a374aabd5fb6da503e9ae4e1e5b612a8afc47b3c475463ab5786e25",
    "2b0d128b283883aa27249fc5d9b8e9cd4877e1cdf2d0e4845f363f315a25b252",
)
LEGACY = (
    "n_routes",
    "guided_routes",
    "seed_literature",
    "guided_seed_literature",
    "seed_organisms",
    "guided_sim",
    "stage2_score",
    "fwd_readout",
    "omni_total",
    "joint_mean",
    "inv_mean",
)


def source(path):
    return pl.scan_parquet(checked(BASE / path, INPUTS[path]))


def owners():
    panel, masks = roster(Path("data"))
    select = masks["v13_C1C2"] | masks["c3"]
    panel = panel.filter(pl.Series(select)).join(
        source(PANEL).select("uid", "qid", "pool").collect(),
        on="uid",
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    m = {name: arr[select] for name, arr in masks.items()}
    cells = {
        "np": m["c3"] & ~m["e180"],
        "e180": m["c3"] & m["e180"],
        "members": m["v13_C1C2"],
        "np_members": m["v13_C1C2"] & (panel["pool"].to_numpy() == "np"),
    }
    require([int(v.sum()) for v in cells.values()] == [97, 141, 607, 99], "wrong panel")
    require(np.all(panel["pool"].to_numpy()[cells["np"]] == "np"), "wrong masked NP")
    require(panel["qid"].n_unique() == len(panel) == 845, "nonunique historic owner")
    return panel, cells


def unfused(values):
    """Keep keys, replace the inherited W1 gap and ranked slot by pre-writer values."""
    for c in ("s", "held", "release", "recomputed"):
        require(values[c].is_finite().all() and not values[c].null_count(), f"missing {c}")
    frame = values.sort("qid", "ik14").with_columns(
        z_composite=z("held") + 2 * z("q"),
        base_gap=pl.col("held") - pl.col("held").max().over("qid"),
        base_rank=pl.col("held").rank("ordinal", descending=True).over("qid").cast(pl.Float64).log(),
    )
    by_formula = ["qid", "formula"]
    checks = frame.with_columns(
        *[
            pl.col(name).rank("min", descending=True).over(by_formula).alias(f"rank_{name}")
            for name in ("s", "held", "z_composite", "release", "recomputed")
        ]
    ).select(
        rows=pl.len(),
        multiple=(pl.len().over(by_formula) > 1).sum(),
        differing_held=(pl.col("rank_held") != pl.col("rank_s")).sum(),
        differing_composite=(pl.col("rank_z_composite") != pl.col("rank_s")).sum(),
        differing_recomputed=(pl.col("rank_recomputed") != pl.col("rank_s")).sum(),
        differing_release=(pl.col("rank_release") != pl.col("rank_s")).sum(),
    )
    print("inherited order on retained rows", checks.to_dicts(), flush=True)
    require(checks["differing_recomputed"].item() == 0, "writer fusion parity failed")
    return frame.drop("z_composite")


def slot_scores(raw):
    """Replay the no-writes Stage A order before the small centered residual.

    All decision weights in this block saw the panel. This explains the
    historical order, but cannot estimate how much of it would transfer.
    """
    bundle = json.loads(checked(Path("configs/v13_v8contract_cleanlib_bundle.json"), BUNDLE).read_text())
    arm = bundle["arm1_within_formula"]
    require(not arm["null_safe_f0"], "different F0 null contract")
    weights = slotfill.Weights.load(
        checked(Path("data/kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"), WEIGHTS)
    )
    keys = raw.select("qid", "ik14")
    lanes = []
    for lane, digest in enumerate(LANES):
        path = checked(SLOTS / f"lane{lane}-v7fix_oof-actual/slot_fill.parquet", digest)
        rows = pl.scan_parquet(path).drop("smiles").filter(~pl.col("written"))
        lanes.append(rows.join(keys.lazy(), on=["qid", "ik14"], how="semi").collect())
    values = pl.concat(lanes)
    require(values.height == len(keys), "incomplete historical slots")
    values = unfused(
        values.join(
            raw.select("qid", "ik14", "formula", "held", "recomputed"), on=["qid", "ik14"], validate="1:1"
        )
    )
    values = values.with_columns(slot_q=pl.col("q"), q=pl.lit(0.0), prior=pl.lit(0.0))
    frame = slotfill.features(values)
    names = weights.names
    w = dict(zip(names, weights.coef, strict=True))
    w["f0_gap"] += arm["hyp_f0_extra"]
    w["f0_rank"] += arm["hyp_f0_rank_extra"]
    drop = {
        "full": (),
        "no_f0": ("f0_",),
        "no_a": ("a_",),
        "no_np": ("generated",),
        "no_release": ("s_gap", "log_rank_w1"),
    }
    matrix = slotfill.design(frame, names) @ np.column_stack(
        [[w[k] if not k.startswith(prefix) else 0 for k in names] for prefix in drop.values()]
    )
    ds = w["s_gap"] * (frame["base_gap"] - frame["s_gap"]).to_numpy()
    dr = w["log_rank_w1"] * (frame["base_rank"] - frame["log_rank_w1"]).to_numpy()
    full = matrix[:, 0]
    cleared = pl.DataFrame(
        {"slot_pre_gap": full + ds, "slot_pre_rank": full + dr, "slot_pre": full + ds + dr}
    )
    require(np.isfinite(cleared.to_numpy()).all(), "nonfinite pre-fusion intervention")
    require(np.isfinite(matrix).all(), "nonfinite slotfill score")
    return (
        frame.select(
            "qid",
            "ik14",
            "slot_q",
            pl.col("generated").cast(pl.Boolean).alias("slot_np"),
            pl.col("s", "release", "f0", "a").name.prefix("slot_"),
        )
        .with_columns([pl.Series("slot_" + k, matrix[:, i]) for i, k in enumerate(drop)])
        .hstack(cleared)
    )


def historical(ids):
    stages = []
    for lane, digest in enumerate(STAGES):
        p = checked(COMP / f"lane-{lane}/stage2.parquet", digest)
        control = checked(COMP.parent / "w1-refit-v2" / f"control-lane-{lane}.parquet", CONTROL[lane])
        held = pl.read_parquet(control).rename({"stage2_score": "held"})
        stage = (
            pl.scan_parquet(p)
            .select(pl.col("qid").cast(pl.Int64), "ik14", "formula", "guided", "generated", "score", *LEGACY)
            .collect()
        )
        require(stage.select("qid", "ik14").equals(held.select("qid", "ik14")), "different control order")
        require(held["held"].is_finite().all() and not held["held"].null_count(), "missing held score")
        stages.append(stage.with_columns(held["held"]).join(ids.select("qid"), on="qid", how="semi"))
    stage = pl.concat(stages).rename({"score": "stage1"}).with_columns(observed=pl.lit(True))
    stage = stage.join(writer_fusion(COMP, stage), on=["qid", "ik14"], validate="1:1")
    tape = pl.scan_parquet(checked(ROOT / "v13_slates.parquet", SLATES))
    frame = (
        tape.filter(pl.col("variant") == "nw_raw")
        .select("qid", "ik14", "mk", "formula", "member", "generated", "guided", "score", "written")
        .join(ids.lazy(), on="qid", how="inner", validate="m:1")
        .collect()
        .join(stage, on=["qid", "ik14"], how="left", validate="1:1")
    )
    require(not frame["written"].any() and not frame["observed"].null_count(), "unmatched no-write stage")
    for field in ("guided", "generated", "formula"):
        require(frame[field].equals(frame[field + "_right"]), "provenance changed")
    require(frame["score"].is_finite().all(), "unscored historical row")
    frame = frame.join(slot_scores(frame), on=["qid", "ik14"], how="left", validate="1:1")
    require(frame["slot_np"].equals(frame["generated"]), "different slot generation flags")
    ordered = frame.sort(["qid", "score", "ik14"], descending=[False, True, False])
    raw = ordered.group_by(["qid", "mk"], maintain_order=True).agg(
        (~pl.col("member").any()).alias("gen"),
        pl.col("generated").any().alias("npgen"),
        pl.col("guided").any().alias("guided"),
        pl.col("score", "held", "ik14").first(),
        pl.col("^slot_.*$").first(),
        pl.col("stage1", *LEGACY).max(),
    )
    all_lists = pl.read_parquet(checked(ROOT / "v13_issued.parquet", ISSUED))
    records = {}
    for variant in ("nw_raw", "nw_oracle", "ship_raw", "ship_oracle"):
        issued = all_lists.filter(pl.col("variant") == variant)
        records[variant] = dict(issued.select("qid", "issued").iter_rows())
    require(raw["mk"].null_count() == 0 and not (raw["mk"] == "").any(), "missing canonical key")
    for q, keys in raw.group_by("qid", maintain_order=True).agg(pl.col("mk").head(25)).iter_rows():
        require(keys == records["nw_raw"][q], "historical issued order failed")
    return raw, records


def modern(ids):
    canonical = (
        source(CANON)
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .select(
            pl.col("uid").alias("query_id"),
            "metric_key",
            "mk",
            "score",
            "is_c3",
            "in_guided",
        )
    )
    key = ["query_id", "metric_key"]
    raw = source(f"{SPLIT}/{TEST}/assembled_candidates.parquet").select(
        *key, "is_c3", "in_guided", "route", "c3_n_support", "c3_seed_sim", "c3_op_prior", "s_ret"
    )
    forward = source(f"{SCORE}/oof_{TEST}.parquet").select(*key, "log_L_E", "delta_ll_E")
    rows = (
        canonical.join(ids.lazy(), left_on="query_id", right_on="uid", how="inner", validate="m:1")
        .join(raw, on=key, how="left", validate="1:1")
        .join(forward, on=key, how="left", validate="1:1")
        .collect()
    )
    for field in ("is_c3", "in_guided"):
        require(rows[field].equals(rows[field + "_right"]), f"changed {field}")
    require(rows["score"].is_finite().all() and not rows["score"].null_count(), "unscored v32 row")
    require(not rows["route"].null_count() and not rows["log_L_E"].null_count(), "missing v32 evidence")
    require(not rows["mk"].null_count() and not (rows["mk"] == "").any(), "unmapped v32 keys")
    out = (
        rows.sort(["qid", "score", "metric_key"], descending=[False, True, False])
        .group_by("qid", "mk", maintain_order=True)
        .agg(
            (pl.col("is_c3").min() > 0).alias("gen"),
            (pl.col("in_guided").max() > 0).alias("guided"),
            pl.col("score", "s_ret", "log_L_E", "delta_ll_E", "route").first(),
            pl.col("c3_n_support", "c3_seed_sim", "c3_op_prior").max(),
        )
    )
    return out


def groups(rows):
    """Contiguous views into one projection, preserving native rank."""
    data = {name: rows[name].to_numpy() for name in rows.columns}
    lo = 0
    out = {}
    for q, n in rows.group_by("qid", maintain_order=True).len().iter_rows():
        require((data["qid"][lo : lo + n] == q).all(), "non-contiguous owner")
        out[q] = {k: v[lo : lo + n] for k, v in data.items() if k != "qid"}
        lo += n
    require(lo == rows.height, "broken grouping")
    return out


def placed(keys, index, feature):
    """Reorder the selected positions only. Preserve original order within tied groups."""
    result = keys.copy()
    result[index] = keys[index[np.argsort(-np.asarray(feature, float), kind="stable")]]
    return result


def proposals(old, new):
    """Fixed supports, common-key evidence substitutions and cross-generator recognition controls."""
    a, b = old["mk"], new["mk"]
    ag, bg = old["gen"], new["gen"]
    ad, bd = ag & old["guided"], bg & new["guided"]
    source_row = {a[i]: i for i in np.flatnonzero(ag)}
    donor = np.array([source_row.get(k, -1) for k in b])
    shared = bg & (donor >= 0)
    guided = shared & bd
    guided[shared] &= old["guided"][donor[shared]]
    matched_np = shared.copy()
    matched_np[shared] &= old["npgen"][donor[shared]]
    both = set(b[shared])
    both_d = set(b[guided])
    legacy, modern = set(b), set(a)
    parts = {
        "old_all": a,
        "new_all": b,
        "old_gen": a[ag],
        "new_gen": b[bg],
        "old_guide": a[ad],
        "new_guide": b[bd],
        "old_gen_common": [k for k in a if k in both],
        "new_gen_common": b[shared],
        "old_guide_common": [k for k in a if k in both_d],
        "new_guide_common": b[guided],
        "old_common": [k for k in a if k in legacy],
        "new_common": [k for k in b if k in modern],
        "old_npgen": a[ag & old["npgen"]],
        "old_npguided": a[ad & old["npgen"]],
        "old_guide_only": a[ad & ~old["npgen"]],
        "new_guide_only": b[bd & (new["route"] == "guided")],
        "new_multi_guide": b[bd & (new["route"] != "guided")],
    }
    slots = np.flatnonzero(bg)
    orders = {}
    listed = np.flatnonzero(ag)
    for arm in ("slot_full", "slot_pre_gap", "slot_pre_rank", "slot_pre", "held"):
        parts["orig_" + arm] = placed(a, listed, old[arm][listed])

    def add(name, index, values):
        values = np.asarray(values, dtype=float)
        values = np.where(np.isfinite(values), values, -np.inf)
        orders[name] = placed(b, index, values)

    stats = {
        "guided": bd,
        "support": new["c3_n_support"],
        "seed": new["c3_seed_sim"],
        "op": new["c3_op_prior"],
        "inverse": new["s_ret"],
        "forward": new["log_L_E"],
        "delta": new["delta_ll_E"],
        "historical": shared,
        "historical_guided": guided,
        "historical_np": matched_np,
    }
    for field, values in stats.items():
        add(field, slots, values[slots])
    ix = np.arange(1, len(slots) + 1)
    support = new["c3_n_support"][slots]
    seed = new["c3_seed_sim"][slots]
    add("rank_agreement", slots, 1 / (4 + ix) + 1 / (4 + rankdata(-support)) + 1 / (4 + rankdata(-seed)))
    shared_rank = np.where(shared, -donor, -len(a) - 1)
    add("historical_first", slots, shared_rank[slots])
    for label, common in (("g", shared), ("d", guided)):
        use = np.flatnonzero(common)
        ix = donor[use]
        add(label + "_order", use, -ix)
        fields = {
            "route_sum": np.nan_to_num(old["n_routes"]) + np.nan_to_num(old["guided_routes"]),
            "seed_lit": np.fmax(old["seed_literature"], old["guided_seed_literature"]),
            "np": old["npgen"],
            "guided": old["guided"],
            **{k: old[k] for k in ("stage1", "held", *LEGACY) if k != "stage2_score"},
            "served_diagnostic": old["stage2_score"],
            **{k: v for k, v in old.items() if k.startswith(("abl_", "slot_"))},
        }
        for name, values in fields.items():
            add(label + "_" + name, use, values[ix])
        for k in ("abl_library_zero", "slot_f0", "slot_a"):
            values = old[k][ix]
            rank = rankdata(-np.where(np.isfinite(values), values, -np.inf))
            add(label + "_agree_" + k, use, -np.arange(1, len(use) + 1) * rank)
    return parts, orders


def read_rr(rows, truth):
    """Read unique issued top 25 per owner, explicitly representing an empty order as one absent slot."""
    lens = [max(1, min(25, len(group))) for group in rows]
    keys = np.concatenate(
        [np.asarray(group[:25], dtype=object) if len(group) else np.array([None], object) for group in rows]
    )
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    present = keys == np.repeat(truth, lens)
    scores = np.repeat(starts, lens) - np.arange(len(keys))
    rr = np.nan_to_num(grouped_rr(starts, present, scores, keys=keys))
    has = np.asarray([label in values for values, label in zip(rows, truth, strict=True)])
    return has, rr


def summarize(panel, cells, tapes, orders):
    truth = panel["truth_key"].to_numpy()
    outcomes = {}
    names = list(cells)
    print("cells", [(k, int(cells[k].sum())) for k in names])
    for name, rows in tapes.items():
        hit, rr = read_rr(rows, truth)
        outcomes[name] = rr
        print(
            name,
            " ".join(f"{hit[m].sum()}/{rr[m].mean():.5f}" for m in cells.values()),
            "np_first",
            int((rr[cells["np"]] == 1).sum()),
        )
    print("deltas")
    ref = outcomes["new_all"]
    groups = np.unique(panel["family"].to_numpy(), return_inverse=True)[1]
    n = int(groups.max()) + 1
    w = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=8192)[:, groups]
    weights = {}
    for k in ("np", "e180"):
        a = w[:, cells[k]]
        weights[k] = a / a.sum(axis=1, keepdims=True)
    contrasts = {}
    for name, rows in orders.items():
        _, rr = read_rr(rows, truth)
        d = rr - ref
        np_d = d[cells["np"]]
        lo, hi = np.quantile(weights["np"] @ np_d, [0.025, 0.975])
        if name.startswith(("g_", "d_")):
            contrasts[name] = d
        print(
            name,
            " ".join(f"{d[m].mean():+.5f}" for m in cells.values()),
            f"npCI [{lo:+.4f},{hi:+.4f}]",
            int((np_d > 0).sum()),
            int((np_d < 0).sum()),
        )
    for arm in ("all", "gen", "gen_common", "guide", "guide_common"):
        contrasts["diff_" + arm] = outcomes["old_" + arm] - outcomes["new_" + arm]
    for name in ("orig_slot_pre", "orig_slot_pre_rank", "orig_slot_pre_gap"):
        contrasts["diff_" + name] = outcomes[name] - outcomes["orig_slot_full"]
    for name, d in contrasts.items():
        if name.startswith(("g_slot_no", "g_slot_pre")):
            baseline = contrasts["g_slot_full"]
        elif name.startswith("g_abl_"):
            baseline = contrasts["g_abl_library_zero"]
        elif name.startswith(("g_", "diff_")):
            baseline = np.zeros_like(d)
        else:
            continue
        shift = d - baseline
        print(
            "paired",
            name,
            *[
                (
                    k,
                    round(float(shift[cells[k]].mean()), 5),
                    np.quantile(weights[k] @ shift[cells[k]], [0.025, 0.975]).round(4).tolist(),
                )
                for k in weights
            ],
        )
    return outcomes


def routes(panel, cells, tapes, modern):
    for name in ("np", "e180", "np_members", "members"):
        mask = cells[name]
        print(
            "median proposals",
            name,
            {
                k: np.median(np.fromiter(map(len, tapes[k]), int)[mask]).item()
                for k in (
                    "old_gen",
                    "new_gen",
                    "old_gen_common",
                    "old_npgen",
                    "old_guide",
                    "new_guide",
                    "old_guide_common",
                    "new_guide_only",
                )
            },
        )
        if name not in ("np", "e180"):
            continue
        counts = Counter()
        for i in np.flatnonzero(mask):
            k = panel["truth_key"][int(i)]
            old = ("np" if k in tapes["old_npgen"][i] else "") + ("g" if k in tapes["old_guide"][i] else "")
            if k in tapes["new_gen"][i]:
                new = modern[panel["qid"][int(i)]]
                route = new["route"][np.flatnonzero(new["mk"] == k).item()]
                if k in tapes["new_guide"][i]:
                    route += "+g"
            else:
                route = "-"
            counts[old or "-", route] += 1
        print("origins", name, dict(counts))


def main():
    panel, cells = owners()
    ids = panel.select("qid", "uid")
    old, issued = historical(ids)
    new = modern(ids)
    ab = interventions(COMP, STAGES, old, new)
    old = old.join(ab, on=["qid", "mk"], how="left", validate="1:1", maintain_order="left")
    print("raw", old.height, new.height, "v32 nulls", new.null_count().rows(), process(), flush=True)
    a, b = groups(old), groups(new)
    empty = {name: arr[:0] for name, arr in next(iter(a.values())).items()}
    print("empty historical orders", len(panel) - len(a), flush=True)
    tapes, orders = defaultdict(list), defaultdict(list)
    for q in panel["qid"]:
        if q not in a:
            require(not issued["nw_raw"].get(q), "unaccounted historic issue")
        parts, applied = proposals(a.get(q, empty), b[q])
        for k, rows in parts.items():
            tapes[k].append(rows)
        for k, rows in applied.items():
            orders[k].append(rows[:25].copy())
        for k, records in issued.items():
            tapes[k].append(records.get(q, []))
    routes(panel, cells, tapes, b)
    summarize(panel, cells, tapes, orders)
    print(process())


if __name__ == "__main__":
    main()
