"""Replay c2-emitted structures using conditional scores from the emitting or alternate writer."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from challenge_f0_evaluate import Anchor, Proposal, insertion

from casmi.chem import morgan_cache, pack_morgan
from casmi.denovo.prepare_hash import digest
from casmi.structure.graph import graph_cache
from casmi.usage import Scope

DATA = Path(__file__).resolve().parents[2] / "data"
MAN = DATA / "eval_lists/v1"
ROOT = DATA / "tmp/toys_20261119/astra/challenge_f0_placement"
OUT = ROOT / "cross_writer/evaluation"
ID = ["qid", "drawing_id"]
KEY = ["qid", "metric_key"]
ARMS = ["F_only", "F_c2_original", "F_c2", "F_aprime", "q_c2", "q_aprime", "F_aprime_rescaled"]
BANDS = ["<.5", ".5–<.7", "≥.7"]


def inputs():
    q = pl.read_parquet(ROOT / "evaluation/query_features.parquet").sort("qid")
    rows = pl.read_parquet(
        MAN / "rows.parquet",
        columns=[
            *KEY,
            "formula",
            "drawing_id",
            "source",
            "admitted50",
            "q_drawing_matches_key",
            "q_cond",
            "issued_smiles",
            "issued_sid",
            "w1_raw_rank",
            "w_rank",
            "incumbent_rank",
            "in_pubchem",
            "in_coconut",
            "in_lotus",
        ],
    ).drop_nulls("metric_key")
    rows = rows.with_columns(
        catalogue=pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus").fill_null(False)
    )
    listed = rows.filter(pl.col("source") == "listed")
    inc = listed.group_by(KEY).agg(pl.col("incumbent_rank").min()).sort("qid", "incumbent_rank")
    new = rows.filter((pl.col("source") == "written") & pl.col("admitted50")).join(inc, on=KEY, how="anti")
    marks = ["qid", "formula"]
    formulas = (
        new.select(marks).drop_nulls().unique().join(listed.select(marks).unique(), on=marks, how="semi")
    )
    assert formulas.height == formulas["qid"].n_unique() == 2741
    x = pl.concat([listed.join(formulas, on=marks, how="semi"), new.join(formulas, on=marks, how="semi")])
    assert x.select(pl.struct(ID).n_unique()).item() == 1098864
    return q, inc, x


def representatives(x):
    return (
        x.with_columns(place=pl.when(pl.col("source") == "listed").then("w1_raw_rank").otherwise("w_rank"))
        .sort("qid", "place", "drawing_id", "issued_sid", nulls_last=True)
        .unique(KEY, keep="first", maintain_order=True)
    )


def fingerprints(smiles):
    """Gather only registered exact-spelling Morgan values, allowing the DB's dense prefix."""
    db = DATA / "e2s/isomers"
    reg = json.loads((graph_cache().root / "database.json").read_text())
    assert reg["store_build"] == json.loads((db / "meta.json").read_text())["build"]
    dense = np.load(db / "fp.npy", mmap_mode="r")
    assert len(dense) == reg["rows"]
    sid = smiles["issued_sid"].fill_null(-1).to_numpy()
    buff = np.zeros((len(smiles), 32), dtype=np.uint64)
    dense_mask = (sid >= 0) & (sid < len(dense))
    take = np.flatnonzero(dense_mask)
    take = take[np.argsort(sid[take])]
    for batch in np.array_split(take, max(1, (len(take) + 16383) // 16384)):
        buff[batch] = dense[sid[batch]]
    missing = smiles.filter(pl.Series(~dense_mask)).select("idx", pl.col("issued_smiles").alias("smiles"))
    cache = morgan_cache()
    found = missing.join(cache.found(missing["smiles"]), on="smiles", validate="m:1")
    cols = cache.columns()
    for part in found.sort("row").iter_slices(n_rows=8192):
        buff[part["idx"].to_numpy()] = pack_morgan(cols["idx"], cols["off"], part["row"].to_numpy())
    return buff, dict(
        unique=len(smiles), db=len(take), sparse=len(found), missing=int((~buff.any(axis=1)).sum())
    )


def similarities(*, missing_only=False):
    q, _, x = inputs()
    reps = representatives(x)
    # Only a query whose true answer was selected under the right formula can carry a measured q margin.
    target_q = reps.select(KEY).join(
        q.filter(pl.col("formula") == pl.col("w1_formula")).select("qid", metric_key="key"),
        on=KEY,
        how="semi",
    )
    if missing_only:
        right = q.filter(pl.col("formula") == pl.col("w1_formula")).select("qid")
        target_q = (
            reps.select("qid")
            .unique()
            .join(right, on="qid", how="semi")
            .join(target_q.select("qid"), on="qid", how="anti")
        )
    reps = reps.join(target_q.select("qid"), on="qid", how="semi")
    draw = (
        reps.select("issued_sid", "issued_smiles")
        .unique()
        .sort("issued_sid", "issued_smiles")
        .with_row_index("idx")
    )
    fps, inventory = fingerprints(draw)
    structs = reps.join(draw, on=["issued_sid", "issued_smiles"], validate="m:1", nulls_equal=True)
    assert structs.height == len(reps)
    aq = (
        q.select("qid", "mol_id", "smiles")
        .join(target_q.select("qid"), on="qid", how="semi")
        .with_row_index("qi")
    )
    afp = np.load(DATA / "e2s/isomers/anchors/fp.npy", mmap_mode="r")[aq["mol_id"].to_numpy()]
    status = np.load(DATA / "e2s/isomers/anchors/status.npy", mmap_mode="r")[aq["mol_id"].to_numpy()]
    bad = status != 0
    afp[bad] = 0
    if bad.any():
        c = morgan_cache()
        m = aq.filter(pl.Series(bad)).select("smiles", "qi")
        found = m.join(c.found(m["smiles"]), on="smiles")
        cols = c.columns()
        afp[found["qi"].to_numpy()] = pack_morgan(cols["idx"], cols["off"], found["row"].to_numpy())
    lookup = structs.select(*KEY, "idx", "drawing_id").join(aq.select("qid", "qi"), on="qid", validate="m:1")
    scores = np.full(len(lookup), np.nan, dtype=np.float64)
    for start in range(0, len(lookup), 16_384):
        part = lookup.slice(start, 16_384)
        a, b = afp[part["qi"].to_numpy()], fps[part["idx"].to_numpy()]
        inter = np.bitwise_count(a & b).sum(1)
        union = np.bitwise_count(a | b).sum(1)
        ok = a.any(1) & b.any(1)
        vals = scores[start : start + len(part)]
        vals[ok] = inter[ok] / union[ok]
    lookup.select(*KEY, "drawing_id").with_columns(pl.Series("tanimoto", scores, nan_to_null=True)).sort(
        KEY
    ).write_parquet(OUT / ("missing_truth_similarity.parquet" if missing_only else "similarity.parquet"))
    return dict(
        queries=aq.height,
        unique_rival_drawings=inventory,
        matches=len(scores),
        finite=int(np.isfinite(scores).sum()),
        unresolved_target_fp=int((~afp.any(axis=1)).sum()),
    )


def centers(frame):
    expr = []
    for name in ["original", "own", "alternate"]:
        expr += [
            pl.col(name).median().alias(name + "_med"),
            (
                pl.col(name).quantile(0.75, interpolation="linear")
                - pl.col(name).quantile(0.25, interpolation="linear")
            ).alias(name + "_iqr"),
        ]
    return (
        frame.filter((pl.col("source") == "listed") & pl.col("f").is_finite())
        .unique(["qid", "formula", "drawing_id"])
        .group_by("qid", "formula")
        .agg(expr)
    )


def evidence(rows, *, parity=False):
    if parity:
        joined = rows.with_columns(q_aprime=pl.col("q_cond"))
    else:
        side = pl.read_parquet(MAN / "q_aprime_step15000/scores.parquet", columns=[*ID, "q_aprime"])
        assert len(side) == side.select(pl.struct(ID).n_unique()).item() == 1098864
        expected = rows.select(ID).unique()
        assert expected.join(side.select(ID), on=ID, how="anti").is_empty()
        joined = rows.join(side, on=ID, validate="m:1")
    scores = pl.read_parquet(MAN / "f0_step4737/scores.parquet").select(*ID, "f0_sum")
    x = joined.join(scores, on=ID, validate="m:1")
    valid = pl.col("q_drawing_matches_key").fill_null(False)
    f, c, a = (pl.col(n) for n in ["f0_sum", "q_cond", "q_aprime"])
    both = valid & c.is_finite() & a.is_finite()
    x = x.with_columns(
        f=pl.when(valid & f.is_finite()).then(f),
        original=pl.when(valid & c.is_finite()).then(c),
        own=pl.when(both).then(c),
        alternate=pl.when(both).then(a),
    )
    coverage = (
        x.group_by("source")
        .agg(
            pl.len(),
            pl.col("f").count(),
            pl.col("original").count(),
            a.is_finite().sum().alias("alternate_finite"),
            pl.col("own").count().alias("joint_finite"),
        )
        .to_dicts()
    )
    x = x.join(centers(x), on=["qid", "formula"], how="left", validate="m:1")
    co, cw, ca = [(pl.col(k) - pl.col(k + "_med")).fill_null(0.0) for k in ["original", "own", "alternate"]]
    scale = (
        pl.when((pl.col("own_iqr") > 0) & (pl.col("alternate_iqr") > 0))
        .then(pl.col("own_iqr") / pl.col("alternate_iqr"))
        .otherwise(1.0)
    )
    x = x.with_columns(
        F_only=pl.col("f"),
        F_c2_original=pl.col("f") + 0.1 * co,
        F_c2=pl.col("f") + 0.1 * cw,
        F_aprime=pl.col("f") + 0.1 * ca,
        q_c2=pl.when(pl.col("f").is_finite()).then(cw),
        q_aprime=pl.when(pl.col("f").is_finite()).then(ca),
        F_aprime_rescaled=pl.col("f") + 0.1 * ca * scale,
    )
    return x, coverage


def score_bindings():
    a = MAN / "q_aprime_step15000"
    f = MAN / "f0_step4737"
    alternate = json.loads((a / "binding.json").read_text())
    forward = json.loads((f / "binding.json").read_text())
    assert alternate["model"]["step"] == 15000 and forward["step"] == 4737
    assert digest(a / "scores.parquet") == alternate["scores_sha256"]
    assert digest(f / "scores.parquet") == forward["files"]["scores.parquet"]["sha256"]
    return {
        "c2_checkpoint": alternate["release_c2"],
        "A_checkpoint": alternate["model"]["sha256"],
        "F_checkpoint": forward["checkpoint_sha256"],
        "A_scores": alternate["scores_sha256"],
        "F_scores": forward["files"]["scores.parquet"]["sha256"],
    }


def issue(q, inc, rows):
    by = (
        rows.group_by(*KEY, "source", "formula")
        .agg(pl.col(ARMS).max(), pl.col("incumbent_rank").min(), pl.col("w_rank").min())
        .sort("qid", "source", "incumbent_rank", "w_rank", "metric_key", nulls_last=True)
    )
    incs = {i: keys for i, keys in inc.group_by("qid", maintain_order=True).agg("metric_key").iter_rows()}
    groups = by.partition_by("qid", as_dict=True)
    records = []
    for i, truth in q.select("qid", "key").iter_rows():
        stock = incs.get(i, [])
        g = groups.get((i,))
        if g is not None:
            listed = g.filter(pl.col("source") == "listed")
            wrote = g.filter(pl.col("source") == "written")
            formula = g["formula"][0]
            assert g["formula"].n_unique() == 1 and len(wrote) > 0
            slots = listed["incumbent_rank"].to_numpy().astype(int) - 1
            assert all(stock[p] == k for p, k in zip(slots, listed["metric_key"], strict=True))
            keys = wrote["metric_key"].to_list()
            ranks = wrote["w_rank"].to_list()
        for arm in ARMS:
            order = stock
            if g is not None:
                vals = listed[arm].to_numpy()
                ok = np.isfinite(vals)
                if ok.any():
                    anchor = Anchor(slots[ok], np.sort(vals[ok]), 0.0)
                    proposals = [
                        Proposal(k, formula, v, r)
                        for k, r, v in zip(keys, ranks, wrote[arm], strict=True)
                        if v is not None
                    ]
                    order = insertion(stock, {formula: anchor}, proposals)
            top = order[:25]
            assert len(set(top)) == len(top)
            records.append(
                (
                    i,
                    arm,
                    top,
                    1.0 / (1 + top.index(truth)) if truth in top else 0.0,
                    len(set(top) - set(stock[:25])),
                )
            )
    return pl.DataFrame(
        records,
        schema={
            "qid": pl.UInt32,
            "arm": pl.String,
            "top": pl.List(pl.String),
            "rr": pl.Float64,
            "new_slots": pl.UInt16,
        },
        orient="row",
    )


def verify_issued(result):
    archived = (
        pl.read_parquet(ROOT / "evaluation/issued25.parquet")
        .filter(pl.col("arm").is_in(["F_only", "insert_0"]))
        .with_columns(pl.col("arm").replace({"insert_0": "F_c2_original"}))
    )
    checked = result.join(archived, on=["qid", "arm"], validate="1:1").with_columns(
        ok=pl.col("top") == pl.col("issued_keys")
    )
    if len(checked) != 5500 or not checked["ok"].all():
        raise AssertionError(
            checked.filter(~pl.col("ok")).select("qid", "arm", "top", "issued_keys").head(3).to_dicts()
        )
    return dict(matched_query_arms=len(checked), matched_slots=int(checked["top"].list.len().sum()))


def baseline_parity():
    q, inc, raw = inputs()
    x, _ = evidence(raw, parity=True)
    out = issue(q, inc, x)
    return verify_issued(out)


@lru_cache(maxsize=1)
def bootstrap_design():
    labels = np.unique(
        pl.read_parquet(ROOT / "evaluation/query_features.parquet", columns=["formula"])["formula"].to_numpy()
    )
    n = len(labels)
    rng = np.random.default_rng(270113)
    counts = np.concatenate([rng.multinomial(n, np.full(n, 1.0 / n), size=64) for _ in range(32)]).astype(
        float
    )
    return labels, counts


def cluster_interval(d, cols):
    """Resample the frozen full-panel formula clusters and recompute each cell's denominator."""
    universe, draws = bootstrap_design()
    labels, idx = np.unique(d["formula"].to_numpy(), return_inverse=True)
    ix = np.searchsorted(universe, labels)
    assert np.array_equal(universe[ix], labels)
    n = len(labels)
    w = d["w"].to_numpy()
    vals = np.column_stack([np.bincount(idx, weights=w * d[c].to_numpy(), minlength=n) for c in cols])
    mass = np.bincount(idx, weights=w, minlength=n)
    sample = draws[:, ix]
    denom = sample @ mass
    estimates = (sample @ vals)[denom > 0] / denom[denom > 0, None]
    lo, hi = np.quantile(estimates, [0.025, 0.975], axis=0)
    return {c: (float(low), float(high)) for c, low, high in zip(cols, lo, hi, strict=True)}


def groups(d, *, overlap=False):
    out = {"all": d}
    strata = ["pool", "cls", "true_origin", "ce_group", "truth_training"]
    if not overlap:
        strata += [
            "query_F",
            "anchor_F",
            "written_F",
            "target_evidence",
            "target_q_support",
            "anchor_joint_q",
            "writes_joint_q",
        ]
    for col in strata:
        if col not in d.columns:
            continue
        for (key,), g in d.group_by(col):
            out[f"{col}={key}"] = g
    for key, g in d.group_by("pool", "cls"):
        out[" ".join(key)] = g
    if not overlap:
        out["focus43"] = d.filter(pl.col("old_raw_rank").is_not_null())
        out["exclude_3_acquisition_mirrors"] = d.filter(~pl.col("qid").is_in([2478, 2524, 2735]))
    return {k: g for k, g in out.items() if len(g)}


def means(d, cols, ci_cols, intervals):
    w = d["w"].to_numpy()
    w = w / w.sum()
    row = dict(n=d.height, formulas=d["formula"].n_unique(), ess=1 / float(w @ w))
    for c in cols:
        row[c] = float(w @ d[c].to_numpy())
    if intervals:
        for c, (lo, hi) in cluster_interval(d, ci_cols).items():
            row[f"lo_{c}"] = lo
            row[f"hi_{c}"] = hi
    return row


def placement_summary(q, issued, arms=None):
    q = q.join(issued.filter(pl.col("arm") == "F_c2").select("qid", own="rr"), on="qid", validate="1:1").join(
        issued.filter(pl.col("arm") == "F_c2_original").select("qid", original="rr"), on="qid", validate="1:1"
    )
    for arm, name in [("q_c2", "own_q_only"), ("F_only", "forward_only")]:
        ref = issued.filter(pl.col("arm") == arm).select("qid", pl.col("rr").alias(name))
        q = q.join(ref, on="qid", validate="1:1")
    if arms is not None:
        issued = issued.filter(pl.col("arm").is_in(arms))
    vals = (
        issued.drop("top")
        .join(q, on="qid", validate="m:1")
        .with_columns(
            delta_510=pl.col("rr") - pl.col("release"),
            delta_498=pl.col("rr") - pl.col("reference_baseline_rr"),
            delta_own=pl.col("rr") - pl.col("own"),
            delta_q_c2=pl.col("rr") - pl.col("own_q_only"),
            delta_F=pl.col("rr") - pl.col("forward_only"),
            orig_loss=(pl.col("release") - pl.col("original")).clip(lower_bound=0),
        )
    )
    vals = vals.with_columns(
        gross=pl.col("delta_510").clip(lower_bound=0),
        gross_498=pl.col("delta_498").clip(lower_bound=0),
        loss_498=(-pl.col("delta_498")).clip(lower_bound=0),
        loss=(-pl.col("delta_510")).clip(lower_bound=0),
        restored=pl.min_horizontal("orig_loss", (pl.col("rr") - pl.col("original")).clip(lower_bound=0)),
        new_harm=pl.when(pl.col("orig_loss") == 0)
        .then((-pl.col("delta_510")).clip(lower_bound=0))
        .otherwise(0.0),
    )
    records = []
    for (arm,), d in vals.group_by("arm"):
        for cell, g in groups(d).items():
            for w in ["uniform", "judge_native", "public_central"]:
                if w == "public_central" and cell != "all":
                    continue
                weight = {
                    "uniform": pl.lit(1.0),
                    "judge_native": pl.col("judge_weight"),
                    "public_central": pl.col("central"),
                }[w]
                h = g.with_columns(w=weight).filter(pl.col("w") > 0)
                if len(h):
                    cols = [
                        "rr",
                        "new_slots",
                        "delta_510",
                        "delta_498",
                        "delta_own",
                        "delta_q_c2",
                        "delta_F",
                        "gross_498",
                        "loss_498",
                        "loss",
                        "gross",
                        "restored",
                        "new_harm",
                    ]
                    ci_cols = ["delta_510", "delta_498", "delta_own", "delta_q_c2", "delta_F", "loss"]
                    estimate = means(
                        h, cols, ci_cols, cell == "all" or cell.startswith(("pool=", "cls=", "ce_group="))
                    )
                    records.append(
                        dict(
                            arm=arm,
                            cell=cell,
                            weight=w,
                            improved=int((h["delta_510"] > 0).sum()),
                            harmed=int((h["delta_510"] < 0).sum()),
                            **estimate,
                        )
                    )
    return pl.DataFrame(records, infer_schema_length=None).sort("cell", "weight", "arm")


def origin_interactions(x, q, *, exposure=False, panels=None, missing_truth=False):
    # A competition identity counts once. The first physical drawing is selected before seeing either score.
    cat = x.filter(pl.col("source") == "listed").group_by(KEY).agg(pl.col("catalogue").any().alias("known"))
    r = representatives(x).join(cat, on=KEY, how="left", validate="m:1")
    d = r.join(
        q.filter(pl.col("w1_formula") == pl.col("formula")).select("qid", truth="key"),
        on="qid",
        validate="m:1",
    )
    target = (
        d.filter(pl.col("metric_key") == pl.col("truth"))
        .drop_nulls(["own", "alternate"])
        .select("qid", truth_c="own", truth_a="alternate")
    )
    assert target["qid"].n_unique() == target.height
    if missing_truth:
        # The origin contrast cancels the true score algebraically. Use zero as a common origin only for
        # computing this difference. Absolute rival-minus-truth margins on these cases stay unreported.
        rivals = d.join(target.select("qid"), on="qid", how="anti").with_columns(
            truth_c=pl.lit(0.0), truth_a=pl.lit(0.0)
        )
        similarity = pl.concat(
            [pl.read_parquet(OUT / f) for f in ("similarity.parquet", "missing_truth_similarity.parquet")]
        )
    else:
        rivals = d.join(target, on="qid", validate="m:1")
        similarity = pl.read_parquet(OUT / "similarity.parquet")
    z = (
        rivals.filter(pl.col("metric_key") != pl.col("truth"))
        .join(similarity, on=[*KEY, "drawing_id"], validate="1:1", how="left")
        .with_columns(complete=pl.col("own").is_not_null() & pl.col("alternate").is_not_null())
    )
    # Every representative was part of the frozen similarity table even when no registered fingerprint exists.
    support = (
        z.group_by("source")
        .agg(pl.len(), pl.col("complete").sum(), pl.col("tanimoto").count(), pl.col("known").sum())
        .to_dicts()
    )
    z = z.filter(pl.col("complete") & pl.col("tanimoto").is_not_null()).with_columns(
        band=pl.when(pl.col("tanimoto") < 0.5)
        .then(pl.lit(BANDS[0]))
        .when(pl.col("tanimoto") < 0.7)
        .then(pl.lit(BANDS[1]))
        .otherwise(pl.lit(BANDS[2])),
        margin_c=pl.col("own") - pl.col("truth_c"),
        margin_a=pl.col("alternate") - pl.col("truth_a"),
    )
    lengths = pl.read_parquet(ROOT / "cross_writer/scoring/inputs.parquet", columns=[*ID, "n_tokens"])
    z = z.join(lengths, on=ID, how="left", validate="m:1")
    frames = []
    catalogue = z.filter((pl.col("source") == "written") | pl.col("known").fill_null(False))
    keep = ["qid", "band", "source", "margin_c", "margin_a", "own_iqr", "alternate_iqr", "n_tokens"]
    splits = [
        ("catalogue", catalogue.select(keep), None, None),
        ("all_incumbent", z.select(keep), None, None),
        ("catalogue_equal_tokens", catalogue.select(keep), pl.col("n_tokens").is_not_null(), "n_tokens"),
    ]
    if exposure:
        flags = pl.read_parquet(OUT / "exposure.parquet")
        pool = catalogue.join(flags, on="metric_key", validate="m:1")
        assert len(pool) == len(catalogue)
        measured_keys = (
            pl.concat(
                [
                    pl.scan_parquet(DATA / f"aligned/{pack}/molecules.parquet")
                    .filter(pl.col("train"))
                    .select(metric_key="key")
                    .collect()
                    for pack in ["wpack", "wpack2"]
                ]
            )
            .drop_nulls()
            .unique()
        )
        pool = pool.with_columns(
            measured_training_address=pl.col("metric_key").is_in(measured_keys["metric_key"].implode())
        )
        states = {}
        for kind in ["prior", "synth", "any"]:
            c = pl.col("c2_" + ("prior" if kind == "any" else kind))
            a = (pl.col("a_prior") | pl.col("a_synth")) if kind == "any" else pl.col("a_" + kind)
            states[kind + "_eligible"] = (
                pl.when(c & a)
                .then(pl.lit("both"))
                .when(c)
                .then(pl.lit("c2_only"))
                .when(a)
                .then(pl.lit("A_only"))
                .otherwise(pl.lit("neither"))
            )
        seen = pl.col("a_prior_seen") | pl.col("a_synth_seen")
        eligible = pl.col("a_prior") | pl.col("a_synth")
        states["A_actual"] = (
            pl.when(seen)
            .then(pl.lit("seen"))
            .when(eligible)
            .then(pl.lit("eligible_unseen"))
            .otherwise(pl.lit("no_eligible_row"))
        )
        states["A_restored_f0"] = (
            pl.when(pl.col("a_restored_seen"))
            .then(pl.lit("seen_restored_synth"))
            .otherwise(pl.lit("no_restored_draw"))
        )
        states["prior_synthetic_cert"] = (
            pl.when(pl.col("certified_neither"))
            .then(pl.lit("confirmed_neither"))
            .when(pl.col("c2_prior"))
            .then(pl.lit("known_prior_member"))
            .otherwise(pl.lit("unresolved_alias"))
        )
        for kind in ["prior", "synth"]:
            states["A_actual_" + kind] = (
                pl.when(pl.col("a_" + kind + "_seen"))
                .then(pl.lit("seen"))
                .when(pl.col("a_" + kind))
                .then(pl.lit("eligible_unseen"))
                .otherwise(pl.lit("no_eligible_row"))
            )
        for name, expression in list(states.items()):
            if name != "prior_synthetic_cert":
                states[name] = (
                    pl.when(pl.col("unknown_prior_alias"))
                    .then(pl.lit("unresolved_alias"))
                    .otherwise(expression)
                )
        pool = pool.with_columns(**states)
        support.extend(
            pool.group_by("source", *states)
            .agg(pl.len().alias("complete_with_fp"), pl.col("qid").n_unique().alias("queries"))
            .to_dicts()
        )
        support.extend(
            pool.filter(pl.col("certified_neither"))
            .group_by("source", "measured_training_address")
            .agg(pl.len().alias("complete_with_fp"), pl.col("qid").n_unique().alias("queries"))
            .to_dicts()
        )
        pool = pool.select(*keep, *states, "measured_training_address")
        splits.append(
            (
                "matched neither and absent measured address",
                pool,
                (pl.col("prior_synthetic_cert") == "confirmed_neither")
                & ~pl.col("measured_training_address"),
                None,
            )
        )
        splits.append(
            (
                "matched neither and equal tokens",
                pool,
                (pl.col("prior_synthetic_cert") == "confirmed_neither") & pl.col("n_tokens").is_not_null(),
                "n_tokens",
            )
        )
        for kind in states:
            for val in sorted(pool[kind].unique()):
                split = f"{kind}={val}"
                splits.append(("matched " + split, pool, pl.col(kind) == val, None))
                splits.append(
                    (
                        "catalogue " + split,
                        pool,
                        (pl.col("source") == "written") | (pl.col(kind) == val),
                        None,
                    )
                )
    for panel, data, condition, extra in splits:
        if panels is not None and panel not in panels:
            continue
        zz = data if condition is None else data.filter(condition).select(keep)
        if not len(zz):
            continue
        keys = ["qid", "band"]
        if extra:
            keys.append(extra)
        g = zz.group_by(*keys, "source").agg(
            pl.col("margin_c", "margin_a").mean(),
            pl.len().alias("identities"),
            pl.col("own_iqr", "alternate_iqr").first(),
        )
        inc = g.filter(pl.col("source") == "listed").select(
            *keys,
            cat_c="margin_c",
            cat_a="margin_a",
            catalogue="identities",
            c_iqr="own_iqr",
            a_iqr="alternate_iqr",
        )
        writes = g.filter(pl.col("source") == "written").select(
            *keys, write_c="margin_c", write_a="margin_a", writes="identities"
        )
        joint = (
            inc.join(writes, on=keys, validate="1:1")
            .with_columns(
                gap_c=pl.col("write_c") - pl.col("cat_c"),
                gap_a=pl.col("write_a") - pl.col("cat_a"),
                panel=pl.lit(panel),
            )
            .with_columns(
                did=pl.col("gap_c") - pl.col("gap_a"),
                scaled_did=pl.when((pl.col("c_iqr") > 0) & (pl.col("a_iqr") > 0)).then(
                    pl.col("gap_c") / pl.col("c_iqr") - pl.col("gap_a") / pl.col("a_iqr")
                ),
            )
        )
        if extra:
            joint = joint.group_by("qid", "band").agg(
                pl.col(
                    "cat_c",
                    "cat_a",
                    "c_iqr",
                    "a_iqr",
                    "write_c",
                    "write_a",
                    "gap_c",
                    "gap_a",
                    "did",
                    "scaled_did",
                ).mean(),
                pl.col("catalogue", "writes").sum(),
                pl.col("panel").first(),
            )
        if len(joint):
            frames.append(joint)
    bands = pl.concat(frames, how="diagonal_relaxed")
    if not missing_truth:
        cat_bands = bands.filter(pl.col("panel") == "catalogue")
        all_bands = cat_bands.filter(pl.col("band").n_unique().over("qid") == len(BANDS)).with_columns(
            panel=pl.lit("catalogue same queries all bands")
        )
        bands = pl.concat([bands, all_bands], how="vertical")
    if missing_truth:
        bands = bands.with_columns(
            pl.lit("catalogue missing scored truth").alias("panel"),
            *[pl.lit(None, dtype=pl.Float64).alias(k) for k in ["cat_c", "cat_a", "write_c", "write_a"]],
        )
    return bands, dict(
        finite_truth_required=not missing_truth,
        selected_queries=rivals["qid"].n_unique(),
        any_matched_band_queries=bands["qid"].n_unique(),
        rivals=support,
    )


def interaction_summary(bands, q):
    cols = ["write_c", "cat_c", "write_a", "cat_a", "gap_c", "gap_a", "did"]
    values = []
    for (panel,), d in bands.group_by("panel"):
        reported = ["gap_c", "gap_a", "did"] if panel == "catalogue missing scored truth" else cols
        agg = d.group_by("qid").agg(
            pl.col(cols + ["scaled_did"]).mean(), pl.col("writes", "catalogue").sum(), pl.len().alias("bands")
        )
        for label, x in [("all", agg)] + [(band, d.filter(pl.col("band") == band)) for band in BANDS]:
            x = x.join(
                q.select(
                    "qid",
                    "pool",
                    "cls",
                    "true_origin",
                    "formula",
                    "judge_weight",
                    "ce_group",
                    "truth_training",
                ),
                on="qid",
                validate="1:1",
            )
            for cell, g in groups(x, overlap=True).items():
                for name, weight in [("uniform", pl.lit(1.0)), ("judge_native", pl.col("judge_weight"))]:
                    h = g.with_columns(w=weight).filter(pl.col("w") > 0)
                    if not len(h):
                        continue
                    use_ci = cell == "all" or cell.startswith(("pool=", "cls=", "ce_group="))
                    est = means(h, reported, ["did"], use_ci)
                    valid = h.drop_nulls("scaled_did")
                    if len(valid):
                        scale = means(valid, ["scaled_did"], ["scaled_did"], use_ci)
                        est.update({k: v for k, v in scale.items() if "scaled_did" in k})
                    values.append(
                        dict(
                            panel=panel,
                            band=label,
                            cell=cell,
                            weight=name,
                            scaled_n=len(valid),
                            write_identities=int(h["writes"].sum()),
                            catalogue_identities=int(h["catalogue"].sum()),
                            **est,
                        )
                    )
    return pl.DataFrame(values, infer_schema_length=None).sort("panel", "band", "cell", "weight")


def emitting_reference(*, exposure=False):
    """Expose the c2 origin contrast and validate exact cancellation with a self comparison."""
    q, _, raw = inputs()
    x, _ = evidence(raw, parity=True)
    panels = None
    if exposure:
        panels = {
            "catalogue",
            "matched prior_synthetic_cert=confirmed_neither",
            "catalogue prior_synthetic_cert=confirmed_neither",
            "matched prior_synthetic_cert=known_prior_member",
            "catalogue prior_synthetic_cert=known_prior_member",
            "matched A_actual=seen",
            "catalogue A_actual=seen",
        }
    bands, support = origin_interactions(x, q, exposure=exposure, panels=panels)
    assert bands["did"].abs().max() == 0
    # One vote per query; first average its supported bands.
    groups = []
    for (panel,), d in bands.group_by("panel"):
        for label, part in [("all", d.group_by("qid").agg(pl.col("gap_c").mean()))] + [
            (b, d.filter(pl.col("band") == b)) for b in BANDS
        ]:
            inp = part.join(q.select("qid", "formula", "pool", "judge_weight"), on="qid", validate="1:1")
            for pool, g in [("all", inp)] + [(k[0], v) for k, v in inp.group_by("pool")]:
                for name, weights in [("uniform", pl.lit(1.0)), ("judge_native", pl.col("judge_weight"))]:
                    cell = g.with_columns(w=weights).filter(pl.col("w") > 0)
                    if len(cell):
                        groups.append(
                            dict(
                                panel=panel,
                                band=label,
                                pool=pool,
                                weight=name,
                                **means(cell, ["gap_c"], ["gap_c"], True),
                            )
                        )
    pl.DataFrame(groups).sort("panel", "band", "pool", "weight").write_parquet(
        OUT / ("emitting_exposure.parquet" if exposure else "emitting_reference.parquet")
    )
    return dict(**support, n_query_bands=bands.height, max_same_scorer_interaction=0.0)


def evaluate(*, native=False):
    bindings = None if native else score_bindings()
    q, inc, raw = inputs()
    ce = pl.read_parquet(
        ROOT / "cross_writer/scoring/ce_flags.parquet", columns=["qid", "multi_ce", "later_only"]
    )
    assert len(ce) == len(q) and not ce.filter(~pl.col("multi_ce") & pl.col("later_only")).height
    q = q.join(
        ce.select(
            "qid",
            ce_group=pl.when(pl.col("multi_ce"))
            .then(pl.lit("any scan multiple CE"))
            .otherwise(pl.lit("at most one CE per scan")),
        ),
        on="qid",
        validate="1:1",
    )
    exposure = pl.read_parquet(OUT / "exposure.parquet")
    q = q.join(
        exposure.select(
            pl.col("metric_key").alias("key"), "a_prior_seen", "a_synth_seen", "unknown_prior_alias"
        ),
        on="key",
        how="left",
        validate="m:1",
    )
    assert q["unknown_prior_alias"].null_count() == 0
    q = q.with_columns(
        truth_training=pl.when(pl.col("a_prior_seen") | pl.col("a_synth_seen"))
        .then(pl.lit("A′ prior or synthetic draw"))
        .when(pl.col("unknown_prior_alias"))
        .then(pl.lit("unknown A′ exposure"))
        .otherwise(pl.lit("no A′ prior or synthetic draw"))
    )
    central = pl.read_parquet(ROOT / "public510/frozen_weights.parquet", columns=["qid", "central"])
    q = q.join(central, on="qid", how="left", validate="1:1")
    x, coverage = evidence(raw, parity=native)
    anchored = x.select("qid", "own_iqr", "alternate_iqr").unique()
    assert anchored["qid"].n_unique() == len(anchored)
    scale = anchored.filter((pl.col("own_iqr") > 0) & (pl.col("alternate_iqr") > 0))
    factors = (scale["own_iqr"] / scale["alternate_iqr"]).to_numpy()
    score_scale = {
        "active_queries": len(anchored),
        "both_iqr_positive": len(scale),
        "c2_over_alternate_iqr_p05_median_p95": np.quantile(factors, [0.05, 0.5, 0.95]).tolist(),
    }
    # Exact joint coverage of the active chosen formula and the issued truth label; it never affects placement.
    truth_rows = (
        x.join(q.select("qid", "key"), on="qid", validate="m:1")
        .filter(pl.col("metric_key") == pl.col("key"))
        .group_by("qid")
        .agg(pl.col("own").is_not_null().any().alias("target_q"))
    )
    q = q.join(truth_rows, on="qid", how="left", validate="1:1").with_columns(
        target_q_support=pl.when(pl.col("target_q").is_null())
        .then(pl.lit("truth outside active rows"))
        .when(pl.col("target_q"))
        .then(pl.lit("both scorers on a drawing"))
        .otherwise(pl.lit("missing common q"))
    )
    for source, label in [("listed", "anchor_joint_q"), ("written", "writes_joint_q")]:
        common = (
            x.filter(pl.col("source") == source)
            .group_by("qid")
            .agg(total=pl.len(), joint=pl.col("own").count())
            .select(
                "qid",
                pl.when(pl.col("joint") == pl.col("total"))
                .then(pl.lit("complete"))
                .when(pl.col("joint") > 0)
                .then(pl.lit("partial"))
                .otherwise(pl.lit("none"))
                .alias(label),
            )
        )
        q = q.join(common, on="qid", how="left", validate="1:1").with_columns(
            pl.col(label).fill_null("no active rows")
        )
    issued = issue(q, inc, x)
    parity = verify_issued(issued)
    native_arms = ["F_c2_original", "F_only", "q_c2"]
    summary = placement_summary(q, issued, native_arms if native else None)
    if native:
        summary.write_parquet(OUT / "native_placement.parquet")
        return dict(own_reference=True, coverage=coverage, parity=parity)
    bands, support = origin_interactions(x, q, exposure=True)
    absent, absent_support = origin_interactions(x, q, panels={"catalogue"}, missing_truth=True)
    assert not len(absent.select("qid").join(bands.select("qid"), on="qid", how="semi"))
    bands = pl.concat([bands, absent], how="diagonal_relaxed")
    inter = interaction_summary(bands, q)
    issued.write_parquet(OUT / "issued.parquet")
    summary.write_parquet(OUT / "placement.parquet")
    bands.write_parquet(OUT / "query_band.parquet")
    inter.write_parquet(OUT / "interaction.parquet")
    return dict(
        coverage=coverage,
        score_bindings=bindings,
        score_scale=score_scale,
        support=support,
        absent_truth_support=absent_support,
        parity=parity,
    )


def target_intervals():
    # Reuse the actual issued orders and matched query-band contrasts. Outcome rows include no
    # estimates from resampling until formulas are clustered at this final summary step.
    q = pl.read_parquet(ROOT / "evaluation/query_features.parquet").select(
        "qid", "key", "formula", "judge_weight", "true_origin", "release", "reference_baseline_rr"
    )
    exposure = pl.read_parquet(OUT / "exposure.parquet").select(
        pl.col("metric_key").alias("key"), (pl.col("a_prior_seen") | pl.col("a_synth_seen")).alias("A_seen")
    )
    q = q.join(exposure, on="key", validate="m:1")
    rr = pl.read_parquet(OUT / "issued.parquet", columns=["qid", "arm", "rr"]).pivot(
        on="arm", index="qid", values="rr"
    )
    q = q.join(rr, on="qid", validate="1:1").with_columns(
        cross_minus_own=pl.col("F_aprime") - pl.col("F_c2"),
        cross_minus_510=pl.col("F_aprime") - pl.col("release"),
        gross_loss=(pl.col("release") - pl.col("F_aprime")).clip(lower_bound=0),
    )
    src = (
        pl.read_parquet(OUT / "query_band.parquet")
        .filter(pl.col("panel") == "catalogue")
        .group_by("qid")
        .agg(pl.col("did").mean())
        .join(q, on="qid", validate="1:1")
    )
    records = []
    for family, d, cols in [
        (
            "placement",
            q,
            [
                "F_aprime",
                "F_c2",
                "F_only",
                "q_aprime",
                "q_c2",
                "release",
                "reference_baseline_rr",
                "cross_minus_own",
                "cross_minus_510",
                "gross_loss",
            ],
        ),
        ("interaction", src, ["did"]),
    ]:
        cells = [("all", d)]
        for column in ["true_origin", "A_seen"]:
            cells += [(f"{column}={k[0]}", a) for k, a in d.group_by(column)]
        for cell, h in cells:
            for label, w in [("uniform", pl.lit(1.0)), ("judge_native", pl.col("judge_weight"))]:
                g = h.with_columns(w=w).filter(pl.col("w") > 0)
                if len(g):
                    records.append(dict(family=family, cell=cell, weight=label, **means(g, cols, cols, True)))
    out = pl.DataFrame(records, infer_schema_length=None).sort("family", "cell", "weight")
    out.write_parquet(OUT / "target_intervals.parquet")
    return dict(rows=len(out))


def run_phase(phase):
    OUT.mkdir(parents=True, exist_ok=True)
    with Scope(interval=0.1, whole=True) as scope:
        if phase in ["chemistry", "chemistry_missing_truth"]:
            result = similarities(missing_only=phase == "chemistry_missing_truth")
        elif phase in ["emitting_reference", "emitting_exposure"]:
            result = emitting_reference(exposure=phase == "emitting_exposure")
        elif phase == "target_intervals":
            result = target_intervals()
        elif phase == "parity":
            result = baseline_parity()
        else:
            result = evaluate(native=phase == "native_placement")
    (OUT / (phase + ".json")).write_text(json.dumps(dict(**result, usage=scope.report()), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=[
            "chemistry",
            "chemistry_missing_truth",
            "parity",
            "emitting_reference",
            "emitting_exposure",
            "native_placement",
            "target_intervals",
            "evaluate",
        ],
    )
    run_phase(parser.parse_args().phase)
