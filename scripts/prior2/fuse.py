"""Family-held NP fusion of signed inverse evidence and structure priors."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from casmi import receipt, usage
from casmi.bench.build import take_rows
from casmi.e2s.isomers import COCONUT, LOTUS, IsomerStore
from casmi.eval.report import prior_score
from casmi.metric import grouped_rr
from casmi.prior2.choice import score
from casmi.prior2.packed_store import PackedStore
from casmi.rank import PARAMS
from scripts.prior2.admit import alias_pairs
from scripts.prior2.legacy_read import REFIT, missing_keys
from scripts.prior2.read_prior import BOARD_SHARES, load_model
from scripts.prior2.v3_np_start import COUNTS, JOIN, KNOWN, MATCHED, NP

FOLDS = range(5)
EVIDENCE = ("inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max")
BASE = (*EVIDENCE, "popularity", "annotation")
FEATURES = {"e": EVIDENCE, "old": BASE, "plant": (*BASE, "plant"), "measurement": (*BASE, "measurement")}
SCORES = "roster/v2/scores/guarded-w1-inverse-ema-v1"
SERIES = "bench/np-series/v1"
RESERVE = "bench/series-guard/confirmation-v1"
PROVENANCE = f"{REFIT}/held-catalogue-inverse/provenance-catalogue-v1"
RIVALS = "tmp/librival_20261121/hard/types/rival_types.parquet"
DRAWING = [*JOIN, "smiles"]


class Inputs:
    def __init__(self, data):
        self.data = data
        self.bound = {}

    def file(self, name, signature=None):
        path = self.data / name
        if name not in self.bound:
            self.bound[name] = receipt.file_digest(path)
        if signature is not None and self.bound[name] != signature:
            raise ValueError(f"Signature mismatch for {name}")
        return path

    def header(self, root):
        return json.loads(self.file(f"{root}/manifest.json").read_text())

    def table(self, root, name, columns=None):
        path = self.file(f"{root}/{name}", self.header(root)["outputs"][name])
        return pl.read_parquet(path, columns=columns)


def freeze(inputs):
    donor = inputs.table(f"{REFIT}/rank/freeze", "queries.parquet", ["qid", "mol_id", "key", "cls", "pool"])
    donor = donor.filter((pl.col("cls") == "C2") & (pl.col("pool") == "np")).select("qid", "mol_id", "key")
    matched = json.loads(inputs.file(f"{MATCHED}/np/result.json").read_text())
    census = json.loads(inputs.file(f"{MATCHED}/census-verification.json").read_text())
    v3_name = "bench/v3/dev/queries.parquet"
    v3 = pl.read_parquet(inputs.file(v3_name, census["inputs"][f"data/{v3_name}"]))
    v3 = v3.filter((pl.col("cls") == "C2") & (pl.col("pool") == "np")).select(
        "qid", "mol_id", pl.col("truth_key").alias("key")
    )
    if len(donor) != 61 or len(v3) != 113 or len(donor.join(v3, on=["qid", "mol_id", "key"])) != 61:
        raise ValueError("The expected exact 61-bag donor overlap is missing")
    raw = (
        pl.scan_parquet(inputs.file(f"{MATCHED}/np-roster.parquet", matched["roster"]))
        .filter("is_true").group_by("qid").agg(pl.col("ik14").unique().sort().alias("aliases"))
        .collect()
    )
    v3 = v3.join(raw, on="qid", validate="1:1").with_columns(
        donor=pl.col("qid").is_in(donor["qid"].implode()), panel=pl.lit("v3"), metric=pl.col("key")
    )
    dev = inputs.table(RESERVE, "members.parquet").filter((pl.col("arm") == "np-series") & (pl.col("role") == "dev"))
    series = inputs.table(SERIES, "queries.parquet", ["qid", "mol_id", "key"])
    series = series.join(dev.select(pl.col("panel_qid").alias("qid")), on="qid", validate="1:1")
    prov = inputs.table(PROVENANCE, "queries.parquet", ["pop", "local", "truth_metric"])
    aliases = prov.filter(pl.col("pop") == "np").select(
        pl.col("local").cast(pl.UInt32).alias("qid"), pl.col("truth_metric").alias("metric")
    )
    series = series.join(aliases, on="qid", validate="1:1").with_columns(
        donor=pl.lit(False), panel=pl.lit("series"), aliases=pl.concat_list("key")
    )
    members = pl.read_parquet(inputs.file("e2s/kgroups/members.parquet"), columns=["mol_id", "group"])
    rows = pl.concat([v3, series], how="diagonal_relaxed").join(members, on="mol_id", how="left", validate="m:1")
    if len(series) != len(dev) or rows.select(pl.col("metric").is_null().any()).item():
        raise ValueError("Incomplete family map")
    parent = {}

    def root(token):
        parent.setdefault(token, token)
        while parent[token] != token:
            parent[token] = parent[parent[token]]
            token = parent[token]
        return token

    for row in rows.iter_rows(named=True):
        tokens = [f"ik:{x}" for x in [row["key"], row["metric"], *row["aliases"]] if x]
        if row["group"] is not None and row["group"] >= 0:
            tokens.append(f"kgroup:{row['group']}")
        roots = {root(token) for token in tokens}
        first = min(roots)
        for token in roots:
            parent[token] = first

    grouped = members.filter(pl.col("group").is_in(rows["group"].drop_nulls().unique().implode()))
    identities = pl.read_parquet(inputs.file("corpus/structures.parquet"),
                                 columns=["mol_id", "key", "train_ik14s"])
    identities = grouped.join(identities, on="mol_id", validate="1:1")
    if len(identities) != len(grouped):
        raise ValueError("Could not resolve all kgroup members")
    for group, key, aliases in identities.select("group", "key", "train_ik14s").iter_rows():
        tokens = {root(f"kgroup:{group}"), *(root(f"ik:{x}") for x in [key, *(aliases or [])] if x)}
        first = min(tokens)
        for token in tokens:
            parent[token] = first

    def fold_of(family):
        return int.from_bytes(hashlib.sha256(family.encode()).digest(), "big") % 5

    families = [root(f"ik:{key}") for key in rows["metric"]]
    folds = [fold_of(family) for family in families]
    veto = pl.DataFrame(
        [(token[3:], fold_of(root(token))) for token in sorted(parent) if token.startswith("ik:")],
        schema={"key": pl.String, "fold": pl.UInt8}, orient="row",
    )
    return rows.with_columns(
        pl.Series("family", families), pl.Series("fold", folds, dtype=pl.UInt8)
    ).sort("panel", "qid"), veto


def v3_data(inputs, model, fold_map):
    result = json.loads(inputs.file(f"{MATCHED}/np/result.json").read_text())
    root = f"{MATCHED}/np/score-0000"
    header = json.loads(inputs.file(f"{root}/manifest.json", result["scoring"]["np/score-0000/manifest.json"]).read_text())
    if header["checkpoint"] != result["checkpoint"] or not header["checkpoint"]["sha256"].startswith("f844f216"):
        raise ValueError("Invalid guarded inverse checkpoint")
    path = inputs.file(f"{root}/inverse.parquet", header["outputs"]["inverse.parquet"])
    inv = pl.read_parquet(path, columns=[*DRAWING, *EVIDENCE])
    rows = pl.read_parquet(inputs.file(f"{MATCHED}/np-roster.parquet", result["roster"]))
    if not rows.select(DRAWING).equals(inv.select(DRAWING)):
        raise ValueError("Signed inverse roster mismatch")
    rows = rows.hstack(inv.select(EVIDENCE)).drop("cat", "formula", "projection_hit").sort("ordinal")
    fallback = missing_keys(inputs.data, rows.filter(pl.col("mkey") == "")["smiles"].unique(), 1)
    rows = rows.join(fallback, on="smiles", how="left", validate="m:1", maintain_order="left").with_columns(
        metric_key=pl.coalesce(pl.col("mkey").replace("", None), "recovered")
    ).drop("mkey", "smiles", "recovered")
    legacy = json.loads((model / "legacy.json").read_text())
    pool = inputs.file("eval_v2g/pool.parquet", legacy["inputs"]["eval_v2g/pool.parquet"])
    meta = pl.from_arrow(take_rows(
        pool, [*JOIN, "in_pubchem", "in_coconut", "in_lotus", "in_library", *COUNTS], rows["ordinal"].to_numpy()
    ))
    if not rows.select(JOIN).equals(meta.select(JOIN)):
        raise ValueError("Signed pool ordinals mismatch")
    rows = rows.hstack(meta.select(NP.alias("annotation"), KNOWN.alias("known"), prior_score().alias("popularity")))
    sidecars = []
    for name, signature in legacy["sidecars"].items():
        if name.startswith("mapped-np-"):
            path = model / "legacy.scores" / name
            if receipt.file_digest(path) != signature:
                raise ValueError(f"Prior score signature mismatch: {name}")
            sidecars.append(pl.read_parquet(path))
    utilities = pl.concat(sidecars).sort("ordinal")
    if not rows.select("qid", "ordinal").equals(utilities.select("qid", "ordinal")):
        raise ValueError("Prior utilities have different support")
    rows = rows.hstack(utilities.select("plant", "measurement"))
    rows = rows.join(fold_map.select("qid", "fold", "donor"), on="qid", validate="m:1")
    return prepare(rows)


def series_data(inputs, model, fold_map):
    header = inputs.header(SCORES)
    policy = tuple(header[field] for field in ("negative_regime", "scope_name", "tie_break"))
    if not header["checkpoint"]["sha256"].startswith("f844f216") or policy != ("strict", "truth_formula", "isomer_row"):
        raise ValueError("Unexpected NP-series inverse score release")
    plan = inputs.file(f"{REFIT}/held-catalogue-inverse/plan/roster.json", header["roster"])
    roster = json.loads(plan.read_text())
    provenance = inputs.header(PROVENANCE)
    if (roster["outputs"]["queries.parquet"] != provenance["inputs"]["queries.parquet"]
            or roster["isomer_build"] != provenance["isomer_build"]):
        raise ValueError("Series inverse and truth provenance differ")
    path = inputs.file(f"{SCORES}/rows.parquet", header["outputs"]["rows.parquet"])
    q = inputs.table(PROVENANCE, "queries.parquet", ["pop", "local", "qid", "truth_metric", "truth_row"])
    q = q.filter(pl.col("pop") == "np").select(
        "qid", pl.col("local").cast(pl.UInt32).alias("local"), "truth_row", "truth_metric"
    ).join(fold_map.select(pl.col("qid").alias("local"), "fold"), on="local", validate="1:1")
    rows = (
        pl.scan_parquet(path).filter(pl.col("pop") == "np").select("qid", "local", "isomer_row", *EVIDENCE)
        .join(q.lazy(), on=["qid", "local"], validate="m:1").collect()
        .drop("qid", "truth_metric").rename({"local": "qid"})
    )
    store = IsomerStore.open(inputs.data / "e2s/isomers", unmasked=True)
    if store.meta["build"] != roster["isomer_build"]:
        raise ValueError("Series inverse uses a different isomer build")
    unique, back = np.unique(rows["isomer_row"].to_numpy(), return_inverse=True)
    flags = (store.flags[unique] & (COCONUT | LOTUS)) != 0
    aliases, rep = alias_pairs(store)
    take = np.isin(rep, unique)
    all_physical = np.r_[unique, aliases[take]]
    representative = np.r_[np.arange(len(unique)), np.searchsorted(unique, rep[take])]
    np.logical_or.at(flags, representative, (store.flags[all_physical] & (COCONUT | LOTUS)) != 0)
    db, ix = np.unique(store.db_row[all_physical], return_inverse=True)
    meta = inputs.data / "db/structures.parquet"
    signature = meta.stat()
    if (signature.st_size, signature.st_mtime_ns) != (store.meta["database"]["bytes"], store.meta["database"]["mtime_ns"]):
        raise ValueError("Catalogue metadata differs from its stored index")
    physical_pop = pl.from_arrow(take_rows(meta, COUNTS, db)).select(prior_score()).to_series().to_numpy()[ix]
    popularity = np.zeros(len(unique))
    np.maximum.at(popularity, representative, physical_pop)
    pack = PackedStore(store.path / "fp.npy", 4)
    coeff = load_model(model)
    utilities = np.concatenate([score(pack.take(unique[i:i + (1 << 16)]), coeff)
                                for i in range(0, len(unique), 1 << 16)])
    keys = unique.astype(str)
    return prepare(rows.with_columns(
        pl.Series("metric_key", keys[back]).replace("", None),
        pl.Series("annotation", flags[back]), pl.Series("popularity", popularity[back]),
        pl.Series("plant", utilities[back, 0]), pl.Series("measurement", utilities[back, 1]),
        pl.col("isomer_row").alias("ordinal"), pl.col("isomer_row").eq(pl.col("truth_row")).alias("is_true"),
        pl.lit(True).alias("known"), pl.lit(False).alias("donor"),
    ).drop("isomer_row", "truth_row").with_columns(pl.col("metric_key").alias("ik14")))


def prepare(rows):
    return rows.with_columns(
        pl.when(pl.col("metric_key").is_not_null()).then(pl.col("popularity").max().over("qid", "metric_key"))
        .otherwise(None).lt(1.5).fill_null(False).alias("gate"),
        pl.any_horizontal([pl.col(c).is_finite() for c in EVIDENCE]).alias("scored"),
    ).with_columns([
        pl.when(pl.col("gate") & pl.col(a).is_finite()).then(pl.col(a)).alias(a)
        for a in ("plant", "measurement")
    ]).sort("qid", "ordinal")


def bags(rows):
    qid = rows["qid"].to_numpy()
    return np.r_[0, 1 + np.flatnonzero(qid[1:] != qid[:-1])] if len(qid) else np.empty(0, dtype=np.int64)


def known_rows(rows):
    admitted = rows.filter(pl.col("known") | pl.col("is_true")).select(JOIN).unique()
    return rows.join(admitted, on=JOIN, how="semi", maintain_order="left")


def donor_sets(rows, family_map, veto, excluded):
    keys = veto.filter(pl.col("fold").is_in(excluded))["key"].implode()
    active = rows.filter(
        pl.col("donor") & ~pl.col("fold").is_in(excluded) & pl.col("scored")
        & pl.col("metric_key").is_not_null()
        & ~pl.col("metric_key").is_in(keys) & ~pl.col("ik14").is_in(keys)
    )
    ranked = (
        active.sort("qid", "joint_mean", "ordinal", descending=[False, True, False], nulls_last=True)
        .with_columns(pl.col("is_true").any().over("qid", "metric_key"))
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .with_columns((~pl.col("is_true")).cast(pl.UInt32).cum_sum().over("qid").alias("neg"))
        .filter(pl.col("is_true") | (pl.col("neg") <= 500))
    )
    expected = family_map.filter(pl.col("donor") & ~pl.col("fold").is_in(excluded)).height
    if ranked.filter("is_true")["qid"].n_unique() != expected:
        raise ValueError(f"Training lost a positive bag after excluding folds {excluded}")
    return ranked


def fit(rows):
    groups = np.diff(np.r_[bags(rows), len(rows)])
    labels = rows["is_true"].cast(pl.Int8).to_numpy()
    return {
        arm: lgb.train({**PARAMS, "seed": 0},
                       lgb.Dataset(rows.select(cols).cast(pl.Float32).to_numpy(), label=labels, group=groups),
                       num_boost_round=100)
        for arm, cols in FEATURES.items()
    }


def predict(rows, boosters):
    threads = PARAMS["num_threads"]
    scores = {}
    for arm in ("e", "old"):
        x = rows.select(FEATURES[arm]).cast(pl.Float32).to_numpy()
        scores[arm] = boosters[arm].predict(x, num_threads=threads)
    for arm in ("plant", "measurement"):
        selected = rows[arm].is_not_null().to_numpy() & rows["scored"].to_numpy()
        scores[arm] = scores["old"].copy()
        if selected.any():
            x = rows.filter(pl.Series(selected)).select(FEATURES[arm]).cast(pl.Float32).to_numpy(writable=True)
            with_head = boosters[arm].predict(x, num_threads=threads)
            x[:, -1] = np.nan
            scores[arm][selected] += with_head - boosters[arm].predict(x, num_threads=threads)
    for values in scores.values():
        values[~rows["scored"].to_numpy()] = np.nan
    return rows.with_columns([pl.Series(f"logit_{arm}", values) for arm, values in scores.items()])


def choice_sets(rows):
    scores = [f"logit_{arm}" for arm in FEATURES]
    keys = (
        known_rows(rows).filter(pl.col("scored") & pl.col("metric_key").is_not_null())
        .group_by("qid", "metric_key").agg(pl.col("is_true").any(), pl.col(scores).max())
        .sort("qid")
    )
    return [(group.select(scores).to_numpy(), group["is_true"].to_numpy()) for group in keys.partition_by("qid")]


def temperature(sets):
    def statistics(log_scale, head):
        scale = np.exp(log_scale)
        losses, confidence, hits = [], [], []
        for matrix, truth in sets:
            logits = matrix[:, head] * scale
            normalizer = logsumexp(logits)
            losses.append(normalizer - logsumexp(logits[truth]))
            confidence.append(np.exp(logits.max() - normalizer))
            hits.append(truth[logits == logits.max()].mean())
        return {"nll": float(np.mean(losses)), "mean_top_probability": float(np.mean(confidence)),
                "top_accuracy": float(np.mean(hits))}

    if not sets or any(not truth.any() for _, truth in sets):
        raise ValueError("Each temperature fit needs labelled held choices")
    result = {}
    for head, arm in enumerate(FEATURES):
        best = minimize_scalar(lambda log: statistics(log, head)["nll"], bounds=(-5, 5), method="bounded")
        if not best.success:
            raise ValueError(f"Temperature fit failed for {arm}")
        result[arm] = {"scale": float(np.exp(best.x)), "raw": statistics(0, head),
                       "calibrated": statistics(best.x, head), "bags": len(sets)}
    return result


def train(v3, series, folds, veto):
    donor = v3.filter("donor")
    inner = {fold: [] for fold in FOLDS}
    counts = {}
    for left, right in combinations(FOLDS, 2):
        rows = donor_sets(donor, folds, veto, [left, right])
        counts[f"{left},{right}"] = training_counts(rows)
        boosters = fit(rows)
        inner[left].extend(choice_sets(predict(donor.filter(pl.col("fold") == right), boosters)))
        inner[right].extend(choice_sets(predict(donor.filter(pl.col("fold") == left), boosters)))
        print(f"Inner ranker {left},{right}: {len(rows)} training keys", flush=True)
    calibrations, v3_pred, series_pred = {}, [], []
    for fold in FOLDS:
        scales = temperature(inner.pop(fold))
        calibrations[str(fold)] = scales
        rows = donor_sets(donor, folds, veto, [fold])
        counts[str(fold)] = training_counts(rows)
        boosters = fit(rows)
        for data, out in ((v3, v3_pred), (series, series_pred)):
            selected = data.filter(pl.col("fold") == fold)
            predicted = predict(selected, boosters).with_columns([
                (pl.col(f"logit_{arm}") * scales[arm]["scale"]).alias(f"logit_{arm}")
                for arm in FEATURES
            ])
            out.append(predicted)
        print(f"Outer ranker {fold}: {len(rows)} training keys", flush=True)
    return pl.concat(v3_pred), pl.concat(series_pred), calibrations, counts


def training_counts(rows):
    return rows.select(
        pl.len().alias("keys"), pl.col("qid").n_unique().alias("bags"),
        *[(pl.col(arm).is_not_null() & pl.col("is_true")).sum().alias(f"{arm}_gated_positives")
          for arm in ("plant", "measurement")],
        *[(pl.col(arm).is_not_null() & ~pl.col("is_true")).sum().alias(f"{arm}_gated_negatives")
          for arm in ("plant", "measurement")],
    ).row(0, named=True)


def metrics(rows, context, library):
    rows = rows.sort("qid", "ordinal")
    truth = rows["is_true"].to_numpy()
    keys = rows["metric_key"].to_numpy()
    starts = bags(rows)
    columns = [f"logit_{arm}" for arm in FEATURES]
    rr = pl.DataFrame({
        "qid": rows["qid"][starts],
        **{arm: grouped_rr(starts, truth, rows[f"logit_{arm}"].to_numpy(), keys) for arm in FEATURES},
        "joint": grouped_rr(starts, truth, rows["joint_mean"].to_numpy(), keys),
    })
    truths = rows.group_by("qid").agg(
        pl.when(pl.col("is_true").any()).then(pl.col("annotation").filter("is_true").any()).alias("annotated"),
        pl.when(pl.col("is_true").any()).then(pl.col("gate").filter("is_true").all()).alias("obscure"),
        pl.col("is_true").sum().alias("truth_drawings"),
        pl.col("metric_key").filter("is_true").drop_nulls().n_unique().alias("truth_keys"),
        pl.col("scored").filter("is_true").any().alias("truth_scored"),
        pl.col("gate").any().alias("any_gated_key"),
    )
    key_scores = (
        rows.filter(pl.col("metric_key").is_not_null()).group_by("qid", "metric_key")
        .agg(pl.col("is_true").any(), pl.col("gate").any(), pl.col(columns).fill_nan(None).max())
    )
    rivals = (
        key_scores.filter(~pl.col("is_true") & pl.col("logit_old").is_finite())
        .sort("qid", "logit_old", "metric_key", descending=[False, True, False])
        .unique("qid", keep="first")
        .select("qid", pl.col("metric_key").alias("rival_key"), pl.col("gate").alias("rival_obscure"),
                pl.col("metric_key").is_in(library).alias("referenced"),
                pl.col(columns).name.suffix("_rival"))
    )
    targets = key_scores.filter("is_true").group_by("qid").agg(pl.col(columns).max().name.suffix("_truth"))
    per_query = (
        context.join(rr, on="qid", how="left", validate="1:1")
        .join(truths, on="qid", how="left", validate="1:1")
        .join(rivals, on="qid", how="left", validate="1:1")
        .join(targets, on="qid", how="left", validate="1:1")
        .with_columns(pl.col(*FEATURES, "joint").fill_nan(None).fill_null(0))
        .sort("qid")
    )
    return per_query, key_scores


def paired(subset):
    if subset.is_empty():
        return {"n": 0}
    deltas = pl.DataFrame({
        "family": subset["family"],
        "old_vs_e": subset["old"] - subset["e"],
        "plant_vs_old": subset["plant"] - subset["old"],
        "measurement_vs_old": subset["measurement"] - subset["old"],
    })
    summary = deltas.group_by("family").agg(pl.len().alias("n"), pl.exclude("family").sum()).sort("family")
    sums = summary.drop("family", "n").to_numpy()
    sizes = summary["n"].to_numpy()
    rng = np.random.default_rng(0)
    draws = rng.integers(len(summary), size=(2000, len(summary)))
    estimates = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None]
    interval = np.quantile(estimates, [.025, .975], axis=0).T
    baseline = {}
    for arm in FEATURES:
        if f"logit_{arm}_truth" in subset.columns:
            a, b = pl.col(f"logit_{arm}_truth"), pl.col(f"logit_{arm}_rival")
            finite = subset.filter(a.is_finite() & b.is_finite())
            baseline[arm] = {"n": len(finite), "truth_preferred": finite.select((a > b).sum()).item(),
                             "tie": finite.select((a == b).sum()).item()}
    return {
        "n": len(subset), "families": len(summary), "mrr25": subset.select(*FEATURES, "joint").mean().row(0, named=True),
        "deltas": deltas.drop("family").mean().row(0, named=True),
        "ci95": dict(zip(deltas.columns[1:], interval.tolist())),
        "fixed_top_rival_preferences": baseline,
    }


def describe(rows):
    truth = pl.col("truth_keys").fill_null(0)
    cells = {"all": paired(rows)}
    for name, scope in (
        ("donor", pl.col("donor")), ("non_donor", ~pl.col("donor")),
        ("annotated", pl.col("annotated")), ("unannotated", ~pl.col("annotated")),
        ("annotation_unavailable", pl.col("annotated").is_null()),
        ("obscure_annotated", pl.col("annotated") & pl.col("obscure")),
        ("obscure_unannotated", ~pl.col("annotated") & pl.col("obscure")),
        ("referenced", pl.col("referenced")), ("unreferenced", ~pl.col("referenced")),
        ("obscure_rival", pl.col("rival_obscure")), ("unfrozen_rival", pl.col("referenced").is_null()),
        ("missing_truth", truth == 0), ("single_truth", truth == 1), ("multi_truth", truth > 1),
        ("single_drawing", pl.col("truth_drawings") == 1), ("multi_drawing", pl.col("truth_drawings") > 1),
    ):
        cells[name] = paired(rows.filter(scope))
    a, u = cells["annotated"], cells["unannotated"]
    cells["annotated_share_sensitivity"] = {
        str(share): ({arm: share * delta + (1 - share) * u["deltas"][arm]
                      for arm, delta in a["deltas"].items()} if a["n"] and u["n"] else None)
        for share in BOARD_SHARES
    }
    return cells


def library_keys(inputs):
    root = f"{REFIT}/reference"
    header = inputs.header(root)
    inputs.file("corpus/spectra_store/meta.parquet", header["library-meta"])
    owners = inputs.table(root, "usable-library-owners.parquet")
    corpus = pl.read_parquet(inputs.file("corpus/structures.parquet"), columns=["mol_id", "key"])
    return owners, corpus.join(owners, on="mol_id", how="semi")["key"].unique().implode()


def fixed_pairs(inputs, keys):
    cohort = pl.read_parquet(inputs.file(RIVALS)).filter(pl.col("cls") == "C2")
    columns = ["gate", *(f"logit_{arm}" for arm in FEATURES)]
    for endpoint, identity in (("truth", "truth_key"), ("rival", "key")):
        cohort = cohort.join(
            keys.select("qid", pl.col("metric_key").alias(identity), pl.col(columns).name.suffix(f"_{endpoint}")),
            on=["qid", identity], how="left", validate="1:1",
        )
    if len(cohort) != 31 or cohort.select(pl.any_horizontal(pl.col("gate_truth", "gate_rival").is_null()).any()).item():
        raise ValueError("The frozen 31 case cohort differs from the signed NP roster")
    return cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "fit"])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists() and args.phase == "freeze":
        raise FileExistsError(args.out)
    if (args.out / "result.json").exists():
        raise FileExistsError(args.out / "result.json")
    args.out.mkdir(exist_ok=True)
    inputs = Inputs(args.data.resolve())
    fold_path = args.out / "folds.parquet"
    veto_path = args.out / "veto.parquet"
    model = inputs.data / "tmp/prior2_20261121/model-v1"
    with usage.Scope(whole=True, interval=.05) as scope:
        if args.phase == "freeze":
            folds, veto = freeze(inputs)
            folds.write_parquet(fold_path)
            veto.write_parquet(veto_path)
            result = {"folds": receipt.file_digest(fold_path), "veto": receipt.file_digest(veto_path), "inputs": inputs.bound,
                      "counts": folds.group_by("panel", "fold", "donor").len().sort("panel", "fold", "donor").to_dicts()}
        else:
            frozen = json.loads((args.out / "freeze.json").read_text())
            if receipt.file_digest(fold_path) != frozen["folds"] or receipt.file_digest(veto_path) != frozen["veto"]:
                raise ValueError("The registered fold map has changed")
            for name, signature in frozen["inputs"].items():
                inputs.file(name, signature)
            folds = pl.read_parquet(fold_path)
            veto = pl.read_parquet(veto_path)
            v3_map = folds.filter(pl.col("panel") == "v3")
            series_map = folds.filter(pl.col("panel") == "series")
            v3 = v3_data(inputs, model, v3_map)
            print(f"Prepared {len(v3)} v3 candidates", flush=True)
            series = series_data(inputs, model, series_map)
            print(f"Prepared {len(series)} series candidates", flush=True)
            v3, series, calibrations, counts = train(v3, series, folds, veto)
            owners, lib = library_keys(inputs)
            catalogue = IsomerStore.open(inputs.data / "e2s/isomers", unmasked=True)
            lib_rows = catalogue.anchors.own[owners["mol_id"].unique().to_numpy()]
            series_lib = pl.Series(np.unique(lib_rows[lib_rows >= 0]).astype(str)).implode()

            outputs, summaries = {}, {}
            for name, rows, context, reference in (
                ("v3_known", known_rows(v3), v3_map, lib), ("v3_all", v3, v3_map, lib),
                ("series_known", series, series_map, series_lib),
            ):
                per_query, keys = metrics(rows, context.select("qid", "family", "fold", "donor"), reference)
                path = args.out / f"{name}.parquet"
                per_query.write_parquet(path)
                outputs[path.name] = receipt.file_digest(path)
                summaries[name] = describe(per_query)
                if name == "v3_all":
                    cases = fixed_pairs(inputs, keys)
                    path = args.out / "fixed_rivals.parquet"
                    cases.write_parquet(path)
                    outputs[path.name] = receipt.file_digest(path)
            result = {"inputs": inputs.bound, "folds": frozen["folds"], "veto": frozen["veto"], "outputs": outputs,
                      "prior": receipt.file_digest(model / "fit.json"),
                      "legacy": receipt.file_digest(model / "legacy.json"),
                      "panels": summaries, "calibrations": calibrations, "fit_rows": counts}
    result["usage"] = scope.report()
    result["builder"] = receipt.file_digest(Path(__file__))
    result["io"] = {key: int(value) for key, value in
                    (line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())}
    receipt.write(args.out / ("freeze.json" if args.phase == "freeze" else "result.json"), result)


if __name__ == "__main__":
    main()
